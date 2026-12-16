import os, gc, argparse, warnings, sys, json, re, string
from pathlib import Path
from collections import defaultdict
import numpy as np
from datetime import datetime
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import amp
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
import pathlib
from transformers import get_cosine_schedule_with_warmup
warnings.filterwarnings("ignore")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.benchmark = False

from src.setup import set_seed, prepare_sample
from src.config.retriever import load_yaml
from src.dataset.retriever import RetrieverDataset, collate_joint_retriever_llm
from src.model.retriever_multi_e2e_2 import MultiIntentRetriever
from src.model.intent_selectors_gumbel_ste import IntentSelectorBridge, SelectCfg
from src.utils.losses import (focal_loss_with_pos_weight, ranking_loss_vectorized,
                             pattern_diversity_loss_intent, compute_emphasis_mask,
                             compute_retriever_losses)
from src.prompt import (create_fact_texts_with_markers_v2, create_fact_texts_without_markers,
                        get_system_prompt)
from src.selection import (per_intent_topk_no_noise, get_per_intent_quota,
                           bernoulli_topk_ste_mask)
from src.training.adpo import run_adaptive_dpo_stage, resolve_best_loss_dir
from src.inference import run_test_inference

def load_retriever_ignore_intent(retriever, state_dict):
    filtered_sd = {
        k: v for k, v in state_dict.items()
        if "intent_embs" not in k
    }
    retriever.load_state_dict(filtered_sd, strict=False)

import torch
import torch.nn.functional as F

import os, psutil, time
PROC = psutil.Process(os.getpid())

CACHE_HIT = 0
CACHE_MISS = 0
HEADER_TOKEN_CACHE = {}  

def cached_tokenize_header(text, tokenizer):
    global CACHE_HIT, CACHE_MISS
    if text in HEADER_TOKEN_CACHE:
        CACHE_HIT += 1
        return HEADER_TOKEN_CACHE[text]
    
    CACHE_MISS += 1
    ids = tokenizer(
        text,
        add_special_tokens=False,
        return_tensors='pt'
    ).input_ids.cpu()
    
    HEADER_TOKEN_CACHE[text] = ids
    return ids

def tokenize_no_cache(text, tokenizer):
    return tokenizer(
        text,
        add_special_tokens=False,
        return_tensors='pt'
    ).input_ids.cpu().squeeze(0)

class EnhancedPaperStylePrompt(nn.Module):
    def __init__(self, hidden_dim, llm_hidden=None):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.llm_hidden = llm_hidden if llm_hidden is not None else hidden_dim

        self.overlap_encoder = nn.Sequential(
            nn.Linear(1, 128),
            nn.ReLU(),
            nn.Linear(128, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(
        self,
        selected_structural,
        structured_facts,
        selected_mask_values,
        tokenizer,
        llm,
        device,
        is_header_list=None,
        triple_mapping=None,
    ):
        K = selected_structural.size(0)
        llm_dtype = next(llm.parameters()).dtype
        embedding_layer = llm.get_input_embeddings()

        if isinstance(triple_mapping, list):
            triple_mapping_dict = {i: triple_mapping[i] for i in range(len(triple_mapping))}
        elif isinstance(triple_mapping, dict):
            triple_mapping_dict = triple_mapping
        else:
            triple_mapping_dict = {}

        ids_list = []
        lens = []
        for i, txt in enumerate(structured_facts):
            is_header = is_header_list[i] if is_header_list else False
            
            if is_header:
                ids = cached_tokenize_header(txt, tokenizer)  # [1, L]
                ids = ids.squeeze(0)  # [L]
            else:
                ids = tokenize_no_cache(txt, tokenizer)  # [L]
            
            ids_list.append(ids)
            lens.append(ids.numel())

        if len(ids_list) == 0:
            return torch.empty((1, 0, self.hidden_dim), device=device, dtype=llm_dtype)

        all_ids_1d = torch.cat(ids_list, dim=0).to(device=device, dtype=torch.long)
        all_emb_1d = embedding_layer.weight.index_select(0, all_ids_1d).to(dtype=llm_dtype)

        embeds_list = []
        offset = 0
        for L in lens:
            embeds_list.append(all_emb_1d[offset:offset + L])
            offset += L

        prompt_blocks = []
        for k_idx in range(len(structured_facts)):
            is_header = is_header_list[k_idx] if is_header_list else False

            if is_header:
                text_embeds = embeds_list[k_idx]
                prompt_blocks.append(text_embeds)
            else:
                actual_k = triple_mapping_dict.get(k_idx, k_idx)
                if actual_k is None or actual_k >= K:
                    continue

                struct_token = selected_structural[actual_k].to(dtype=llm_dtype)
                text_embeds = embeds_list[k_idx]
                mask_value = selected_mask_values[actual_k].to(dtype=llm_dtype)
                text_embeds = text_embeds * mask_value

                block = torch.cat([struct_token.unsqueeze(0), text_embeds], dim=0)
                prompt_blocks.append(block)

        neural_prompt = torch.cat(prompt_blocks, dim=0).unsqueeze(0).to(dtype=llm_dtype)
        return neural_prompt

def to_llm(x, llm):
    p = next(llm.parameters())
    return x.to(device=p.device, dtype=p.dtype)

cot_prompt = (
    'Format your above answers by listing each answer on a separate line, '
    'starting with the prefix "ans:".'
)

@torch.no_grad()
# ===== Training Loop =====
def run_epoch(args, dataloader, retriever, triple_proj, enhanced_prompt_module,
              llm, tokenizer, optimizer, device, mode="train",
              bridge=None, epoch=0, enable_e2e=False, scheduler=None):
    
    train_selector_now = (mode == "train" and (epoch >= args.train_selector_after))
    
    embedding_layer = llm.get_input_embeddings()
    sys_prompt_text = get_system_prompt()
    llm_dtype = next(llm.parameters()).dtype

    kg_start_ids = tokenizer(
        "\n\nKnowledge (sorted by importance):\n",
        add_special_tokens=False,
        return_tensors='pt'
    ).input_ids.to(device)
    kg_start_embeds = to_llm(embedding_layer(kg_start_ids), llm)
    
    kg_end_ids = tokenizer("\n\n", add_special_tokens=False, return_tensors='pt').input_ids.to(device)
    kg_end_embeds = to_llm(embedding_layer(kg_end_ids), llm)
    
    ans_lead_ids = tokenizer("Answer:\n", add_special_tokens=False, return_tensors='pt').input_ids.to(device)
    ans_lead_embeds = to_llm(embedding_layer(ans_lead_ids), llm)
    
    if mode == "train":
        triple_proj.train()
        enhanced_prompt_module.train()
        llm.train()

        if train_selector_now:
            bridge.selector.wae.train()
            for p in bridge.selector.wae.parameters():
                p.requires_grad = True
        else:
            bridge.selector.wae.eval()
            for p in bridge.selector.wae.parameters():
                p.requires_grad = False

        if enable_e2e:
            retriever.train()
            for p in retriever.parameters():
                p.requires_grad = True
        else:
            retriever.eval()
            for p in retriever.parameters():
                p.requires_grad = False
    else:
        retriever.eval()
        triple_proj.eval()
        enhanced_prompt_module.eval()
        llm.eval()
        bridge.selector.wae.eval()
        for p in retriever.parameters(): p.requires_grad = False
        for p in bridge.selector.wae.parameters(): p.requires_grad = False

    losses = []
    accum = 0.0
    gas = args.gradient_accumulation_steps if mode == "train" else 1
    epoch_stats = {
        'lm_losses': [], 'ret_losses': [],
        'div_losses': [],
        'total_losses': [],
    }

    for step, sample in enumerate(tqdm(dataloader, desc=f"{mode} epoch {epoch}")):
        (h_id_tensor, r_id_tensor, t_id_tensor, q_emb, entity_embs,
         num_non_text_entities, relation_embs, topic_entity_one_hot,
         target_triple_probs, a_entity_id_list) = prepare_sample(device, sample)
        q_emb = q_emb.to(device=device)
        entity_embs = entity_embs.to(device=device)
        relation_embs = relation_embs.to(device=device)
        if torch.is_floating_point(topic_entity_one_hot):
            topic_entity_one_hot = topic_entity_one_hot.to(device=device)
        intent_embs, _, _ = bridge.select(q_emb)

        if intent_embs is not None:
            intent_embs = intent_embs.to(device=device)

        with torch.set_grad_enabled(mode == "train" and enable_e2e):
            logits_TI, entity_features = retriever(
                h_id_tensor, r_id_tensor, t_id_tensor, q_emb,
                entity_embs, num_non_text_entities,
                relation_embs, topic_entity_one_hot,
                external_intents=intent_embs,
                return_entity_features=True
            )
        
        T, I = logits_TI.shape
        k_each = get_per_intent_quota(I, args.per_intent_total)

        # ===== Gumbel sampling or deterministic selection =====
        if mode == "train":
            intent_masks = bernoulli_topk_ste_mask(logits_TI, k_each, t=0.5)
        else:
            intent_masks = per_intent_topk_no_noise(logits_TI, k_each)
        intent_masks = intent_masks.to(dtype=logits_TI.dtype)

        entity_list = sample["text_entity_list"] + sample["non_text_entity_list"]

        # ===== Consensus score =====
        s_sum = intent_masks.sum(dim=1)  # [T]
        h_embs = entity_features[h_id_tensor] 
        r_embs = relation_embs[r_id_tensor]
        t_embs = entity_features[t_id_tensor]

        triple_inputs = torch.cat([h_embs, r_embs, t_embs], dim=1)
        triple_embeds = triple_proj(triple_inputs)  
        triple_embeds = triple_embeds.to(dtype=llm_dtype)  
        triple_embeds = F.normalize(triple_embeds, p=2, dim=1)
        mask = compute_emphasis_mask(
            s_sum=s_sum,
            I=I,
            beta=args.emphasis_beta,
            mode=args.emphasis_mode,
            dtype=llm_dtype,
            device=device,
        )        
        weighted_structural = triple_embeds * mask.unsqueeze(-1)

        if args.use_consensus_bias:
            bias_input = s_sum.unsqueeze(-1)
            bias_vecs = enhanced_prompt_module.overlap_encoder(bias_input)  
            bias_vecs = F.normalize(bias_vecs, p=2, dim=1)
            bias_vecs = bias_vecs.to(dtype=llm_dtype)
            weighted_structural = weighted_structural + bias_vecs

        sel_mask = s_sum > 0  
        sel_indices = torch.nonzero(sel_mask, as_tuple=True)[0]
        if sel_indices.numel() == 0:
            sel_indices = torch.topk(mask, k=1).indices  
        
        selected_structural = weighted_structural[sel_indices]  
        selected_mask_values = mask[sel_indices] 
        selected_s_sum = s_sum[sel_indices]  

        structured_facts, is_header_list, triple_mapping = create_fact_texts_with_markers_v2(
            entity_list, sample, sel_indices,
            selected_s_sum,
        )
        
        neural_prompt_weighted = enhanced_prompt_module(
            selected_structural,     
            structured_facts,        
            selected_mask_values,   
            tokenizer,
            llm,
            device,
            is_header_list=is_header_list,
            triple_mapping=triple_mapping
        )
        qtext = sample["question"].strip()
        if not qtext.endswith("?"):
            qtext += "?"

        messages = [
            {"role": "system", "content": sys_prompt_text},
            {"role": "user", "content": f"Question:\n{qtext}\n{cot_prompt}"}
        ]

        chat_ids = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors='pt'
        ).to(device)
        chat_embeds = to_llm(embedding_layer(chat_ids), llm)  


        inputs_prefix_weighted = torch.cat(
            [chat_embeds, kg_start_embeds, neural_prompt_weighted,
             kg_end_embeds, ans_lead_embeds], dim=1
        )

        answers = [a for a in sample.get('a_entity', [])
                   if isinstance(a, str) and a.strip()]
        if len(answers) == 0:
            answers = ["not available"]

        # ===== Training =====
        if mode == "train":
            with amp.autocast(device_type='cuda', dtype=torch.bfloat16):
                gold_text = "\n".join([f"ans: {a}" for a in answers]) + tokenizer.eos_token
                gold_ids = tokenizer(
                    gold_text, add_special_tokens=False, truncation=True,
                    max_length=64, return_tensors='pt'
                ).input_ids.to(device)

                gold_embeds = to_llm(embedding_layer(gold_ids), llm)  

                inputs_full_w = torch.cat([inputs_prefix_weighted, gold_embeds], dim=1)
                att_mask = torch.ones(inputs_full_w.size()[:-1],
                                      dtype=torch.long, device=device)

                labels = torch.full((1, inputs_full_w.size(1)), -100, device=device)
                start_idx = inputs_prefix_weighted.size(1)
                labels[0, start_idx:start_idx + gold_ids.size(1)] = gold_ids[0]

                lm_out = llm(inputs_embeds=inputs_full_w,
                             attention_mask=att_mask,
                             labels=labels)
                lm_loss = lm_out.loss
                
                if enable_e2e:
                    ret_loss, div_loss = compute_retriever_losses(args, logits_TI, target_triple_probs)
                else:
                    ret_loss = logits_TI.sum() * 0.0
                    div_loss = logits_TI.sum() * 0.0

                total = (
                    args.rho_llm * lm_loss +
                    args.rho_ret * ret_loss +
                    div_loss
                ) / gas
            epoch_stats['lm_losses'].append(lm_loss.item())  
            epoch_stats['ret_losses'].append(ret_loss.item()) 
            epoch_stats['div_losses'].append(div_loss.item()) 
            unscaled_total = (
                args.rho_llm * lm_loss +
                args.rho_ret * ret_loss +
                div_loss
            )
            epoch_stats['total_losses'].append(unscaled_total.item())  

            total.backward()
            accum += float(total.item())

            if (step + 1) % gas == 0:
                train_params = (
                    list(retriever.parameters()) +
                    list(triple_proj.parameters()) +
                    list(enhanced_prompt_module.parameters()) +
                    list(bridge.selector.wae.parameters()) +
                    [p for p in llm.parameters() if p.requires_grad]
                )

                torch.nn.utils.clip_grad_norm_(train_params, 1.0)

                optimizer.step()
                if scheduler:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                losses.append(accum)
                accum = 0.0

        else:
            with torch.no_grad():
                with amp.autocast(device_type='cuda', dtype=torch.bfloat16):
                    gold_text = "\n".join([f"ans: {a}" for a in answers]) + tokenizer.eos_token
                    gold_ids = tokenizer(
                        gold_text, add_special_tokens=False, truncation=True,
                        max_length=64, return_tensors='pt'
                    ).input_ids.to(device)

                    gold_embeds = to_llm(embedding_layer(gold_ids), llm)  # 🔥 embedding_layer
                    inputs_full = torch.cat([inputs_prefix_weighted, gold_embeds], dim=1)

                    am = torch.ones(inputs_full.size()[:-1], dtype=torch.long, device=device)
                    labels = torch.full((1, inputs_full.size(1)), -100, device=device)
                    labels[0, inputs_prefix_weighted.size(1):
                              inputs_prefix_weighted.size(1) + gold_ids.size(1)] = gold_ids[0]

                    out = llm(inputs_embeds=inputs_full, attention_mask=am, labels=labels)
                    lm_loss = out.loss

                    if enable_e2e:
                        ret_loss, div_loss = compute_retriever_losses(args, logits_TI, target_triple_probs)
                        total = (args.rho_llm * lm_loss + args.rho_ret * ret_loss + div_loss)
                    else:
                        total = lm_loss
                    losses.append(float(total.item()))

        del neural_prompt_weighted, triple_embeds, weighted_structural
    gc.collect()
    torch.cuda.empty_cache()
            
    if mode == "train" and accum > 0:
        train_params = (
            list(retriever.parameters()) +
            list(triple_proj.parameters()) +
            list(enhanced_prompt_module.parameters()) +
            list(bridge.selector.wae.parameters()) +
            [p for p in llm.parameters() if p.requires_grad]
        )

        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        optimizer.step()
        if scheduler:
            scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(accum)

    avg = float(sum(losses) / max(1, len(losses)))
    print(f"[{mode}] Loss: {avg:.4f}")

    return avg, epoch_stats
@torch.no_grad()
# ===== Argument Parser =====
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default="configs/retriever/webqsp.yaml")
    p.add_argument('--model_name', default="meta-llama/Meta-Llama-3.1-8B-Instruct")
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--retriever_ckpt', type=str, default='',
                   help='Optional retriever warm-start checkpoint (intent embeddings are re-initialized)')
    p.add_argument('--load_selector_from_retriever_ckpt', action='store_true')
    p.add_argument('--load_from_joint', action='store_true')
    p.add_argument('--joint_dir', type=str, default='')
    p.add_argument('--device', default="cuda:0")
    p.add_argument('--save_dir', type=str, default="enhanced_joint_runs")
    p.add_argument('--patience', type=int, default=3)
    p.add_argument('--gradient_accumulation_steps', type=int, default=8)
    p.add_argument('--per_intent_total', type=int, default=150)
    p.add_argument('--intent_run_dir', type=str,
                   default='artifacts/intent_selector/webqsp',
                   help='Output directory of train_intent_selector.py (beta.npy, ckpt.pt, ...)')
    p.add_argument('--g_cache', type=str,
                   default='artifacts/intent_selector/webqsp/G.pt',
                   help='Vocabulary embedding cache (G.pt) written by train_intent_selector.py')
    p.add_argument('--cum_threshold', type=float, default=0.4)
    p.add_argument('--min_k', type=int, default=1)
    p.add_argument('--max_k', type=int, default=4)
    p.add_argument('--end_to_end', action='store_true')
    p.add_argument('--freeze_retriever_epochs', type=int, default=0)

    p.add_argument('--rho_llm', type=float, default=0.5)
    p.add_argument('--rho_ret', type=float, default=0.5)
    p.add_argument('--rank_weight', type=float, default=0.5)
    p.add_argument('--diversity_weight', type=float, default=0.0)
    p.add_argument('--train_selector_after', type=int, default=0)
    p.add_argument('--grad_to_beta', action='store_true')
    p.add_argument('--tau_gumbel', type=float, default=0.5,
                   help='Gumbel temperature for intent selection (intent_selectors_gumbel_ste)')
    p.add_argument('--do_test', action='store_true')
    p.add_argument('--test_split', type=str, default='test')
    p.add_argument('--test_output', type=str, default='results/predictions_test.jsonl')
    p.add_argument('--gen_max_new_tokens', type=int, default=64)
    p.add_argument('--fixed_total_test', type=int, default=100)

    p.add_argument('--use_pattern_div', action='store_true', default=True)
    p.add_argument('--no_pattern_div', dest='use_pattern_div', action='store_false')

    p.add_argument('--pattern_div_weight', type=float, default=0.4)
    p.add_argument('--pattern_k', type=int, default=100)
    p.add_argument('--pattern_temp', type=float, default=0.1)

    p.add_argument('--pattern_use_pos_mask', action='store_true', default=True)
    p.add_argument('--no_pattern_pos_mask', dest='pattern_use_pos_mask', action='store_false')

    p.add_argument('--pattern_cap', type=int, default=None)

    p.add_argument('--lr_retriever', type=float, default=3e-5)
    p.add_argument('--lr_projector', type=float, default=5e-6)
    p.add_argument('--lr_llm', type=float, default=1e-5)
    p.add_argument('--lr_prompt', type=float, default=1e-5)
    p.add_argument('--lr_selector', type=float, default=1e-6)

    p.add_argument('--use_consensus_bias', action='store_true')
    p.add_argument('--emphasis_beta', type=float, default=1.0)

    p.add_argument('--use_adaptive_dpo', action='store_true', default=False)
    p.add_argument('--ref_model_name', type=str, default="")  # empty => use model_name
    p.add_argument('--dpo_epochs', type=int, default=5)
    p.add_argument('--dpo_beta', type=float, default=0.1)
    p.add_argument('--dpo_sft_weight', type=float, default=1.0)
    p.add_argument('--dpo_target', type=str, default='gold', choices=['gold', 'generated'])
    p.add_argument('--dpo_skip_ties', action='store_true', default=True)
    p.add_argument('--dpo_tau_f1', type=float, default=0.02)
    p.add_argument('--dpo_tau_logp', type=float, default=1.0)
    p.add_argument('--dpo_eval_max_new_tokens', type=int, default=32)
    p.add_argument('--dpo_logp_max_len', type=int, default=64)
    p.add_argument('--dpo_sft_max_len', type=int, default=64)
    p.add_argument('--dpo_debug_n', type=int, default=10)
    p.add_argument('--dpo_max_steps', type=int, default=0)
    p.add_argument('--dpo_plain_sft_scale', type=float, default=0.5)
    p.add_argument('--dpo_tie_sft_scale', type=float, default=0.1)

    args = p.parse_args()

    # ===== Fixed settings used in the paper (not exposed on the CLI) =====
    args.emphasis_mode = 'all'          # Eq. (12): emphasize all selected triples proportionally to s_sum
    args.select_mode = 'topk_ste'       # Gumbel-Top-k + STE
    args.freeze_encoder = False         # train the selector encoder
    args.freeze_decoder = True          # freeze the decoder; only the encoder is trained
    args.deterministic_select = True    # no Gumbel noise (deterministic top-n), STE kept
    return args

# ===== Main Function =====



def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)

    pathlib.Path(args.save_dir).mkdir(parents=True, exist_ok=True)

    # keep the best-loss checkpoint directory
    best_loss_dir = os.path.join(args.save_dir, "best_loss")
    pathlib.Path(best_loss_dir).mkdir(parents=True, exist_ok=True)
    eval_log_path = os.path.join(args.save_dir, "epoch_evaluations.jsonl")

    print(f"\n{'='*60}")
    print(f"[Processing Method] EMPHASIS-BASED")
    print(f"  Emphasis Beta:   {args.emphasis_beta}")
    print(f"  Consensus Bias:  {'ENABLED' if args.use_consensus_bias else 'DISABLED'}")
    print(f"{'='*60}\n")

    # ===== Load config =====
    config = load_yaml(args.config)
    retriever_cfg = config["retriever"].copy()
    emb_size = retriever_cfg["emb_size"]
    topic_pe = retriever_cfg.get("topic_pe", True)
    DDE_kwargs = {
        "num_rounds": retriever_cfg.get("num_rounds", 2),
        "num_reverse_rounds": retriever_cfg.get("num_reverse_rounds", 2),
    }
    max_intents = 4

    # ===== Tokenizer / LLM =====
    tok = AutoTokenizer.from_pretrained(args.model_name, token=os.getenv("HF_TOKEN"))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )

    llm = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        device_map="auto",
        quantization_config=bnb,
        torch_dtype=torch.bfloat16,
        token=os.getenv("HF_TOKEN"),
    )
    llm.gradient_checkpointing_enable()
    llm.config.use_cache = False
    llm = prepare_model_for_kbit_training(llm)

    if not args.load_from_joint:
        lora = LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        llm = get_peft_model(llm, lora)
        print("[INFO] Initialized new LoRA")

    # ===== Retriever / Projector / Prompt =====
    retriever = MultiIntentRetriever(
        emb_size=emb_size,
        topic_pe=topic_pe,
        DDE_kwargs=DDE_kwargs,
        num_intents=max_intents,
    ).to(device)

    entity_feature_dim = emb_size
    if topic_pe:
        entity_feature_dim += 2

    num_rounds = DDE_kwargs["num_rounds"]
    num_reverse_rounds = DDE_kwargs["num_reverse_rounds"]
    dde_dim = (num_rounds + num_reverse_rounds) * 2
    entity_feature_dim += dde_dim

    projector_input_dim = entity_feature_dim + emb_size + entity_feature_dim
    d_mid = max(emb_size, llm.config.hidden_size // 2)

    triple_proj = nn.Sequential(
        nn.Linear(projector_input_dim, d_mid),
        nn.GELU(),
        nn.Linear(d_mid, llm.config.hidden_size),
        nn.LayerNorm(llm.config.hidden_size),
    ).to(device=device)

    enhanced_prompt = EnhancedPaperStylePrompt(hidden_dim=llm.config.hidden_size).to(device)

    # ===== Intent Selector / Checkpoint Loading =====
    # (this section keeps your original logic; only minimal refactors)
    run_dir_path = None

    if args.load_from_joint:
        if not args.joint_dir:
            raise ValueError("--load_from_joint requires --joint_dir")

        print(f"\n{'='*60}")
        print(f"[INFO] Loading Joint Training checkpoint from {args.joint_dir}")
        print(f"{'='*60}")

        retriever_path = os.path.join(args.joint_dir, "retriever_best.pth")
        if not os.path.exists(retriever_path):
            raise FileNotFoundError(f"Retriever checkpoint not found: {retriever_path}")
        ckpt = torch.load(retriever_path, map_location="cpu")
        retriever.load_state_dict(ckpt["retriever_state_dict"], strict=False)

        saved_intent_run_dir = ckpt.get("intent_run_dir", "").strip()
        saved_g_cache = ckpt.get("g_cache", "").strip()
        if not saved_intent_run_dir and args.intent_run_dir:
            saved_intent_run_dir = args.intent_run_dir
        if not saved_g_cache and args.g_cache:
            saved_g_cache = args.g_cache

        proj_path = os.path.join(args.joint_dir, "triple_proj_best.pth")
        if not os.path.exists(proj_path):
            raise FileNotFoundError(f"Triple proj checkpoint not found: {proj_path}")
        sd = torch.load(proj_path, map_location="cpu")
        triple_proj.load_state_dict(sd["triple_proj_state_dict"], strict=True)
        print("[INFO] ✓ Loaded triple_proj")

        prompt_path = os.path.join(args.joint_dir, "enhanced_prompt_best.pth")
        if not os.path.exists(prompt_path):
            raise FileNotFoundError(f"Enhanced prompt checkpoint not found: {prompt_path}")
        sd = torch.load(prompt_path, map_location="cpu")
        enhanced_prompt.load_state_dict(sd["enhanced_prompt_state_dict"], strict=True)
        print("[INFO] ✓ Loaded enhanced_prompt")

        lora_path = os.path.join(args.joint_dir, "lora_best")
        if not os.path.exists(lora_path):
            raise FileNotFoundError(f"LoRA checkpoint not found: {lora_path}")
        llm = PeftModel.from_pretrained(llm, lora_path)
        print("[INFO] ✓ Loaded LLM LoRA from checkpoint")

        if not saved_intent_run_dir or not saved_g_cache:
            msg = []
            if not saved_intent_run_dir:
                msg.append("intent_run_dir not found. Use --intent_run_dir")
            if not saved_g_cache:
                msg.append("g_cache not found. Use --g_cache")
            raise ValueError("\n".join(msg))

        run_dir_path = Path(saved_intent_run_dir).expanduser().resolve()
        if not run_dir_path.is_dir():
            raise FileNotFoundError(f"[Selector] intent_run_dir not found: {run_dir_path}")

        bridge = IntentSelectorBridge(
            run_dir=str(run_dir_path),
            g_cache=saved_g_cache,
            device=args.device,
            select_cfg=SelectCfg(
                cum_threshold=args.cum_threshold,
                min_k=args.min_k,
                max_k=args.max_k,
                grad_to_beta=args.grad_to_beta,
                tau_gumbel=args.tau_gumbel,
                select_mode=args.select_mode,
                freeze_encoder=args.freeze_encoder,
                freeze_decoder=args.freeze_decoder,
                use_gumbel=not args.deterministic_select,
            ),
        )

        selector_path = os.path.join(args.joint_dir, "selector_best.pth")
        if os.path.exists(selector_path):
            sd = torch.load(selector_path, map_location="cpu")
            bridge.selector.wae.load_state_dict(sd["selector_state_dict"], strict=False)
            print("[INFO] ✓ Loaded selector")
        else:
            print("[WARNING] Selector checkpoint not found, using initialized selector")

        print(f"{'='*60}\n")

    elif args.load_selector_from_retriever_ckpt:
        if not args.retriever_ckpt:
            raise ValueError("--load_selector_from_retriever_ckpt requires --retriever_ckpt")

        ckpt = torch.load(args.retriever_ckpt, map_location="cpu")
        model_sd = ckpt.get("model_state_dict", ckpt)
        retriever.load_state_dict(model_sd, strict=False)

        saved_intent_run_dir = (ckpt.get("intent_run_dir") or "").strip()
        saved_g_cache = (ckpt.get("g_cache") or "").strip()
        if args.intent_run_dir:
            saved_intent_run_dir = args.intent_run_dir
        if args.g_cache:
            saved_g_cache = args.g_cache

        run_dir_path = Path(saved_intent_run_dir).expanduser().resolve()
        if not run_dir_path.is_dir():
            raise FileNotFoundError(f"[Selector] intent_run_dir not found: {run_dir_path}")

        bridge = IntentSelectorBridge(
            run_dir=str(run_dir_path),
            g_cache=saved_g_cache,
            device=args.device,
            select_cfg=SelectCfg(
                cum_threshold=args.cum_threshold,
                min_k=args.min_k,
                max_k=args.max_k,
                grad_to_beta=args.grad_to_beta,
                tau_gumbel=args.tau_gumbel,
                select_mode=args.select_mode,
                freeze_encoder=args.freeze_encoder,
                freeze_decoder=args.freeze_decoder,
                use_gumbel=not args.deterministic_select,
            ),
        )
        if "selector_state_dict" in ckpt:
            bridge.selector.wae.load_state_dict(ckpt["selector_state_dict"], strict=False)

    else:
        if args.retriever_ckpt:
            sd = torch.load(args.retriever_ckpt, map_location="cpu")
            model_sd = sd.get("model_state_dict", sd)
            load_retriever_ignore_intent(retriever, model_sd)
            # retriever.load_state_dict(model_sd, strict=False)

        if not args.intent_run_dir or not args.g_cache:
            raise ValueError("Requires --intent_run_dir and --g_cache")

        run_dir_path = Path(args.intent_run_dir).expanduser().resolve()
        if not run_dir_path.is_dir():
            raise FileNotFoundError(f"[Selector] intent_run_dir not found: {run_dir_path}")

        bridge = IntentSelectorBridge(
            run_dir=args.intent_run_dir,
            g_cache=args.g_cache,
            device=args.device,
            select_cfg=SelectCfg(
                cum_threshold=args.cum_threshold,
                min_k=args.min_k,
                max_k=args.max_k,
                grad_to_beta=args.grad_to_beta,
                tau_gumbel=args.tau_gumbel,
                select_mode=args.select_mode,
                freeze_encoder=args.freeze_encoder,
                freeze_decoder=args.freeze_decoder,
                use_gumbel=not args.deterministic_select,
            ),
        )

    # align dtype / device
    bridge.selector.wae = bridge.selector.wae.to(device)
    bridge.G = bridge.G.to(device)
    if hasattr(bridge, "beta") and bridge.beta is not None:
        bridge.beta = bridge.beta.to(device)
    if hasattr(bridge, "T") and bridge.T is not None:
        bridge.T = bridge.T.to(device)
    # ===== Optimizer / Scheduler =====
    param_groups = [
        {"params": retriever.parameters(), "lr": args.lr_retriever},
        {"params": triple_proj.parameters(), "lr": args.lr_projector},
        {"params": enhanced_prompt.parameters(), "lr": args.lr_prompt},
        {"params": bridge.selector.wae.parameters(), "lr": args.lr_selector},
        {"params": [p for p in llm.parameters() if p.requires_grad], "lr": args.lr_llm},
    ]
    optimizer = AdamW(param_groups, weight_decay=0.001)

    train_ds = RetrieverDataset(config=config, split="train")
    val_ds = RetrieverDataset(config=config, split="val")

    train_loader = DataLoader(
        train_ds,
        batch_size=1,
        shuffle=True,
        collate_fn=collate_joint_retriever_llm,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds[:5000],
        batch_size=1,
        shuffle=False,
        collate_fn=collate_joint_retriever_llm,
        pin_memory=True,
    )

    steps_per_epoch = max(1, len(train_loader) // max(1, args.gradient_accumulation_steps))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(0.15 * total_steps))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    # track the best checkpoint
    best_val_loss, best_loss_epoch = float("inf"), 0
    patience = 0

    print(f"\n{'='*60}")
    print("[Training Mode] Joint Training (no DPO)")
    print(f"  - End-to-end retriever: {args.end_to_end}")
    print(f"  - Rho LLM: {args.rho_llm}")
    print(f"  - Rho Ret: {args.rho_ret}")

    # ===== Training Loop =====
    for ep in range(args.epochs):
        enable_e2e = args.end_to_end and (ep + 1) > args.freeze_retriever_epochs

        tr_loss, tr_stats = run_epoch(
            args,
            train_loader,
            retriever,
            triple_proj,
            enhanced_prompt,
            llm,
            tok,
            optimizer,
            device,
            mode="train",
            bridge=bridge,
            epoch=ep + 1,
            enable_e2e=enable_e2e,
            scheduler=scheduler,
        )

        va_loss, va_stats = run_epoch(
            args,
            val_loader,
            retriever,
            triple_proj,
            enhanced_prompt,
            llm,
            tok,
            None,
            device,
            mode="val",
            bridge=bridge,
            epoch=ep + 1,
            enable_e2e=enable_e2e,   # when the retriever is trained, validate with the same objective
            scheduler=None,
        )

        with open(eval_log_path, "a") as f:
            log_entry = {
                "epoch": ep + 1,
                "train_loss": tr_loss,
                "val_loss": va_loss,
                "use_consensus_bias": args.use_consensus_bias,
            }
            f.write(json.dumps(log_entry) + "\n")

        print(f"[Epoch {ep+1}] Train {tr_loss:.4f} | Val {va_loss:.4f}")

        # ===== (A) Save BEST by VAL LOSS (drives early stopping) =====
        if va_loss < best_val_loss:
            best_val_loss, best_loss_epoch, patience = va_loss, ep + 1, 0
            Path(best_loss_dir).mkdir(parents=True, exist_ok=True)

            torch.save(
                {
                    "epoch": best_loss_epoch,
                    "retriever_state_dict": retriever.state_dict(),
                    "best_val_loss": best_val_loss,
                    "config": config,
                    "intent_run_dir": str(run_dir_path),
                    "g_cache": args.g_cache,
                    "use_consensus_bias": args.use_consensus_bias,
                },
                os.path.join(best_loss_dir, "retriever_best.pth"),
            )
            torch.save(
                {"epoch": best_loss_epoch, "triple_proj_state_dict": triple_proj.state_dict()},
                os.path.join(best_loss_dir, "triple_proj_best.pth"),
            )
            torch.save(
                {"epoch": best_loss_epoch, "enhanced_prompt_state_dict": enhanced_prompt.state_dict()},
                os.path.join(best_loss_dir, "enhanced_prompt_best.pth"),
            )
            torch.save(
                {"epoch": best_loss_epoch, "selector_state_dict": bridge.selector.wae.state_dict()},
                os.path.join(best_loss_dir, "selector_best.pth"),
            )
            llm.save_pretrained(os.path.join(best_loss_dir, "lora_best"))

            print(
                f"[BEST-LOSS] Saved @ epoch {best_loss_epoch} "
                f"(val_loss={best_val_loss:.4f})"
            )
        else:
            patience += 1
            print(f"[PATIENCE] {patience}/{args.patience}")
            if patience >= args.patience:
                print("[EARLY STOP]")
                break

    print(f"\n[Done] Best LOSS {best_val_loss:.4f} @ epoch {best_loss_epoch}")

    # ===================== Adaptive DPO (ADPO) Stage =====================
    # After joint training (or loading with --load_from_joint), run ADPO if --use_adaptive_dpo is set.
    if args.use_adaptive_dpo:
        print(f"\n{'='*60}")
        print("[Training Mode] Adaptive DPO (LLM-only)")
        print(f"  - dpo_epochs: {args.dpo_epochs}")
        print(f"  - dpo_beta:   {args.dpo_beta}")
        print(f"  - sft_weight: {args.dpo_sft_weight}")
        print(f"{'='*60}\n")

        # use joint_dir with --load_from_joint, otherwise the freshly saved save_dir/best_loss
        ckpt_src = args.joint_dir if (args.load_from_joint and args.joint_dir) else best_loss_dir
        ckpt_dir = resolve_best_loss_dir(ckpt_src)
        print(f"[DPO] Using ckpt_dir = {ckpt_dir}")

        # ---- load frozen modules ----
        ckpt = torch.load(os.path.join(ckpt_dir, "retriever_best.pth"), map_location="cpu")
        retriever.load_state_dict(ckpt["retriever_state_dict"], strict=False)
        retriever.eval()

        sd = torch.load(os.path.join(ckpt_dir, "triple_proj_best.pth"), map_location="cpu")
        triple_proj.load_state_dict(sd["triple_proj_state_dict"], strict=True)
        triple_proj.eval()

        sd = torch.load(os.path.join(ckpt_dir, "enhanced_prompt_best.pth"), map_location="cpu")
        enhanced_prompt.load_state_dict(sd["enhanced_prompt_state_dict"], strict=True)
        enhanced_prompt.eval()

        sd = torch.load(os.path.join(ckpt_dir, "selector_best.pth"), map_location="cpu")
        bridge.selector.wae.load_state_dict(sd["selector_state_dict"], strict=False)
        bridge.selector.wae.eval()

        lora_best_dir = os.path.join(ckpt_dir, "lora_best")

        # ---- policy = base + lora_best (train) ----
        bnb_policy = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        base_policy = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            device_map="auto",
            quantization_config=bnb_policy,
            torch_dtype=torch.bfloat16,
            token=os.getenv("HF_TOKEN"),
        )
        base_policy = prepare_model_for_kbit_training(base_policy)
        policy_llm = PeftModel.from_pretrained(base_policy, lora_best_dir)
        policy_llm.train()
        policy_llm.config.use_cache = False

        # LoRA-only trainable
        for n, p in policy_llm.named_parameters():
            if "lora" in n.lower() or "adapter" in n.lower():
                p.requires_grad = True
            else:
                p.requires_grad = False

        trainable = sum(p.numel() for p in policy_llm.parameters() if p.requires_grad)
        print(f"[DPO] policy trainable params: {trainable:,}")
        assert trainable > 0

        # ---- ref = frozen snapshot of initial policy (same lora_best) ----
        bnb_ref = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        base_ref = AutoModelForCausalLM.from_pretrained(
            args.model_name,   # the reference model is the same base model
            device_map="auto",
            quantization_config=bnb_ref,
            torch_dtype=torch.bfloat16,
            token=os.getenv("HF_TOKEN"),
        )
        base_ref = prepare_model_for_kbit_training(base_ref)
        ref_llm = PeftModel.from_pretrained(base_ref, lora_best_dir)
        ref_llm.eval()
        ref_llm.config.use_cache = False
        for p in ref_llm.parameters():
            p.requires_grad = False

        run_adaptive_dpo_stage(
            args=args,
            train_loader=train_loader,
            retriever=retriever,
            triple_proj=triple_proj,
            enhanced_prompt=enhanced_prompt,
            bridge=bridge,
            policy_llm=policy_llm,
            ref_llm=ref_llm,
            tokenizer=tok,
            device=device,
            best_loss_dir=ckpt_dir,
        )

        del ref_llm, policy_llm
        gc.collect()
        torch.cuda.empty_cache()

    # ===== TEST PHASE =====
    if args.do_test:

        def load_and_test(best_dir_to_use: str, tag: str, lora_dir: str = None):
            print(f"\n[TEST-{tag}] loading weights from: {best_dir_to_use}")

            ckpt = torch.load(os.path.join(best_dir_to_use, "retriever_best.pth"), map_location="cpu")
            retriever.load_state_dict(ckpt["retriever_state_dict"], strict=False)
            retriever.eval()

            sd = torch.load(os.path.join(best_dir_to_use, "triple_proj_best.pth"), map_location="cpu")
            triple_proj.load_state_dict(sd["triple_proj_state_dict"], strict=True)
            triple_proj.eval()

            sd = torch.load(os.path.join(best_dir_to_use, "enhanced_prompt_best.pth"), map_location="cpu")
            enhanced_prompt.load_state_dict(sd["enhanced_prompt_state_dict"], strict=False)
            enhanced_prompt.eval()

            sd = torch.load(os.path.join(best_dir_to_use, "selector_best.pth"), map_location="cpu")
            bridge.selector.wae.load_state_dict(sd["selector_state_dict"], strict=False)
            bridge.selector.wae.eval()

            best_lora_dir = lora_dir or os.path.join(best_dir_to_use, "lora_best")

            bnb_local = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            base_llm = AutoModelForCausalLM.from_pretrained(
                args.model_name,
                device_map="auto",
                quantization_config=bnb_local,
                torch_dtype=torch.bfloat16,
                token=os.getenv("HF_TOKEN"),
            )
            llm_test = PeftModel.from_pretrained(base_llm, best_lora_dir)
            llm_test.eval()
            llm_device = llm_test.get_input_embeddings().weight.device
            test_ds = RetrieverDataset(config=config, split=args.test_split, skip_no_path=False)
            test_loader = DataLoader(
                test_ds,
                batch_size=1,
                shuffle=False,
                collate_fn=collate_joint_retriever_llm,
                pin_memory=True,
            )

            old_out = args.test_output
            if old_out.endswith(".jsonl"):
                args.test_output = old_out.replace(".jsonl", f"_{tag}.jsonl")
            else:
                args.test_output = old_out + f"_{tag}"

            run_test_inference(
                args,
                test_loader,
                retriever,
                triple_proj,
                enhanced_prompt,
                llm_test,
                tok,
                llm_device,
                bridge,
            )

            args.test_output = old_out

        if args.use_adaptive_dpo:
            # frozen modules from the joint checkpoint + ADPO LoRA
            load_and_test(ckpt_dir, "dpo_final",
                          lora_dir=os.path.join(args.save_dir, "dpo_final", "lora_dpo"))
        else:
            load_and_test(best_loss_dir, "best_loss")

    print(f"\n{'='*60}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
