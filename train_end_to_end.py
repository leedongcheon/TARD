import os, gc, argparse, warnings, sys, json, re, subprocess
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
from src.model.intent_aware_retriever import MultiIntentRetriever
from src.model.intent_selector import IntentSelectorBridge, SelectCfg
from src.settings import DATASETS, SEED, LLM_NAME, INTENT_SELECTION, JOINT, ADPO, get_paths
import re
import string
import os

def resolve_best_loss_dir(path: str) -> str:
    path = os.path.abspath(path)

    def has_ckpt(d):
        return (
            os.path.exists(os.path.join(d, "retriever_best.pth")) and
            os.path.exists(os.path.join(d, "triple_proj_best.pth")) and
            os.path.exists(os.path.join(d, "enhanced_prompt_best.pth")) and
            os.path.exists(os.path.join(d, "selector_best.pth")) and
            os.path.exists(os.path.join(d, "lora_best"))
        )

    if has_ckpt(path):
        return path

    cand = os.path.join(path, "best_loss")
    if has_ckpt(cand):
        return cand

    raise FileNotFoundError(
        f"Cannot find best_loss checkpoint files in:\n"
        f"  - {path}\n"
        f"  - {cand}\n"
        f"Expected files: retriever_best.pth, triple_proj_best.pth, enhanced_prompt_best.pth, "
        f"selector_best.pth, lora_best/."
    )

def _norm_scoring(s: str) -> str:
    s = s.lower()
    exclude = set(string.punctuation)
    s = "".join(ch for ch in s if ch not in exclude)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"\b(<pad>)\b", " ", s)
    return " ".join(s.split())

def _match_scoring(s1: str, s2: str) -> bool:
    return _norm_scoring(s2) in _norm_scoring(s1)

def _to_text_scoring(x):
    if isinstance(x, (list, tuple)):
        return "\n".join(map(str, x))
    return "" if x is None else str(x)

def _remove_duplicates(xs):
    seen, out = set(), []
    for x in xs:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out

def _get_pred_scoring(prediction, split=None):
    prediction = _to_text_scoring(prediction)

    if split is not None:
        return [p for p in prediction.split(split) if p]

    res = [p for p in prediction.split("\n") if 'ans:' in p and 'none' not in p.lower()]
    if len(res) >= 1:
        res = [p for p in res if "ans: not available" not in p.lower()
                          and "ans: no information available" not in p.lower()]
    return _remove_duplicates(res)

def _double_check_from_question(question: str) -> bool:
    q = (question or "").lower()
    return any(k in q for k in [
        'when', 'what year', 'which year', 'where', 'sport',
        'what countr', 'language', 'nba finals', 'world series'
    ])

def hit_any_score_scoring(prediction_text: str, gold_list: list[str], question: str) -> float:
    prediction_text = _to_text_scoring(prediction_text)
    answer = sorted(_remove_duplicates(gold_list or []), key=len, reverse=True)
    double_check = _double_check_from_question(question)

    for a in answer:
        if "ans:" in prediction_text.lower():
            all_pred = _get_pred_scoring(prediction_text)
            for each_pred in all_pred:
                if _match_scoring(each_pred, a):
                    return 1.0
                elif double_check and _match_scoring(a, each_pred.split('ans:')[-1].strip()):
                    return 1.0
        else:
            if _match_scoring(prediction_text, a):
                return 1.0
            elif double_check:
                for each_pred in prediction_text.split("\n"):
                    if _match_scoring(a, each_pred):
                        return 1.0
    return 0.0
def f1_any_score_scoring(prediction_text: str, gold_list: list[str], question: str) -> float:
    prediction_text = _to_text_scoring(prediction_text)
    answer = sorted(_remove_duplicates(gold_list or []), key=len, reverse=True)
    double_check = _double_check_from_question(question)

    pred_list = prediction_text.split("\n") if isinstance(prediction_text, str) else prediction_text

    f1, p, r = f1_any_style_scoring(pred_list, answer, double_check)
    return float(f1)

def first_pred_scoring(prediction_text: str) -> str:
    pred_list = _get_pred_scoring(prediction_text)
    if len(pred_list) == 0:
        prediction_text = _to_text_scoring(prediction_text)
        return prediction_text.strip()
    return pred_list[0]
def hit1_corrected_score_scoring(prediction_text: str, gold_list: list[str], question: str) -> float:
    prediction_text = _to_text_scoring(prediction_text)
    answer = sorted(_remove_duplicates(gold_list or []), key=len, reverse=True)
    double_check = _double_check_from_question(question)

    if len(answer) == 0:
        return 0.0

    first_pred = first_pred_scoring(prediction_text)
    if not first_pred:
        return 0.0

    for a in answer:
        if _match_scoring(first_pred, a):
            return 1.0
        if double_check:
            if _match_scoring(a, first_pred.split('ans:')[-1].strip()):
                return 1.0
    return 0.0

def f1_any_style_scoring(prediction_list, answer, double_check):
    if len(prediction_list) == 0:
        return 0.0, 0.0, 0.0

    matched = 0
    prediction_str = "\n".join(prediction_list)
    all_pred = _get_pred_scoring(prediction_str)

    for a in answer:
        if _match_scoring(prediction_str, a):
            matched += 1
        elif double_check:
            for each_pred in list(all_pred):
                if _match_scoring(a, each_pred.split('ans:')[-1].strip()):
                    matched += 1
                    all_pred.remove(each_pred)
                    break

    precision = matched / len(prediction_list) if len(prediction_list) else 0.0
    recall = matched / len(answer) if len(answer) else 0.0
    if precision + recall == 0:
        return 0.0, precision, recall
    f1 = 2 * precision * recall / (precision + recall)
    return float(f1), float(precision), float(recall)

def load_retriever_ignore_intent(retriever, state_dict):
    filtered_sd = {
        k: v for k, v in state_dict.items()
        if "intent_embs" not in k
    }
    retriever.load_state_dict(filtered_sd, strict=False)
def focal_loss_with_pos_weight(logits, targets, alpha=0.75, gamma=2.0):
    targets_expanded = targets.unsqueeze(-1)
    bce = F.binary_cross_entropy_with_logits(
        logits, targets_expanded.expand_as(logits), reduction='none'
    )
    pt = torch.exp(-bce)
    alpha_t = torch.where(targets_expanded.expand_as(logits) == 1, alpha, 1 - alpha)
    focal = alpha_t * (1 - pt) ** gamma * bce
    return focal.mean()

def ranking_loss_vectorized(logits, targets, margin=2.0):
    pos_mask = targets > 0.5
    neg_mask = ~pos_mask
    if pos_mask.sum() == 0 or neg_mask.sum() == 0:
        return logits.sum() * 0
    pos_logits = logits[pos_mask]
    neg_logits = logits[neg_mask]
    diff = pos_logits.unsqueeze(1) - neg_logits.unsqueeze(0)
    loss = F.relu(margin - diff).mean()
    return loss

def topk_decorrelation_loss(logits, k=100, eps=1e-6):
    if logits.numel() == 0 or logits.size(1) <= 1:
        return logits.sum() * 0
    T = logits.size(0)
    k = min(k, T)
    mx = logits.max(dim=1)[0]
    topk_idx = torch.topk(mx, k=k, largest=True)[1]
    x = torch.sigmoid(logits[topk_idx])
    x = x - x.mean(dim=0, keepdim=True)
    x = x / (x.std(dim=0, keepdim=True) + eps)
    C = (x.t() @ x) / x.size(0)
    mask = ~torch.eye(C.size(0), device=C.device, dtype=torch.bool)
    return (C[mask] ** 2).mean()
def pattern_diversity_loss_intent(
    scores_IT,
    k=100,
    temperature=0.1,
    positive_mask_T=None,
    cap=None,
    eps=1e-6,
):
    if scores_IT.dim() != 2:
        raise ValueError(f"scores_IT must be 2D (I,T), got {scores_IT.shape}")

    I, T = scores_IT.shape
    if I <= 1 or T == 0:
        return scores_IT.sum() * 0.0

    k = min(int(k), int(T))
    topk_indices = torch.topk(scores_IT, k, dim=-1).indices
    union_indices = torch.unique(topk_indices.reshape(-1))

    if cap is not None and union_indices.numel() > cap:
        max_scores = scores_IT[:, union_indices].max(dim=0)[0]
        top_cap = torch.topk(max_scores, k=int(cap), largest=True).indices
        union_indices = union_indices[top_cap]

    scores_subset = scores_IT[:, union_indices]

    if positive_mask_T is not None:
        pos_subset = positive_mask_T[union_indices]
        scores_subset = scores_subset.clone()
        scores_subset[:, pos_subset] = -100.0

    P = F.softmax(scores_subset / max(float(temperature), eps), dim=-1)

    P = P - P.mean(dim=1, keepdim=True)
    P = P / (P.std(dim=1, keepdim=True) + eps)

    C = (P @ P.t()) / (P.size(1) + eps)
    mask = ~torch.eye(I, dtype=torch.bool, device=C.device)
    return C[mask].abs().mean()


def get_llm_embed_device(llm):
    return llm.get_input_embeddings().weight.device

@torch.no_grad()
def precompute_static_embeds_for_llm(llm, tokenizer):
    dev = get_llm_embed_device(llm)
    emb = llm.get_input_embeddings()

    kg_start = "\n\nKnowledge (sorted by importance):\n"
    kg_end   = "\n\n"
    ans_lead = "Answer:\n"

    kg_start_ids = tokenizer(kg_start, add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
    kg_end_ids   = tokenizer(kg_end,   add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
    ans_lead_ids = tokenizer(ans_lead, add_special_tokens=False, return_tensors="pt").input_ids.to(dev)

    return emb, emb(kg_start_ids), emb(kg_end_ids), emb(ans_lead_ids)

@torch.no_grad()
def build_prefix_embeds(llm, tokenizer, sys_prompt_text, qtext, cot_prompt,
                        emb_layer, kg_start_embeds, kg_end_embeds, ans_lead_embeds, neural_prompt):
    dev = get_llm_embed_device(llm)
    if not qtext.endswith("?"):
        qtext += "?"
    messages = [
        {"role": "system", "content": sys_prompt_text},
        {"role": "user", "content": f"Question:\n{qtext}\n{cot_prompt}"}
    ]
    chat_ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(dev)
    chat_embeds = emb_layer(chat_ids)
    return torch.cat([chat_embeds, kg_start_embeds, neural_prompt, kg_end_embeds, ans_lead_embeds], dim=1)
@torch.no_grad()
def greedy_generate_from_prefix(llm, tokenizer, prefix_embeds, max_new_tokens):
    import torch

    device = prefix_embeds.device
    was_training = llm.training
    orig_use_cache = getattr(llm.config, "use_cache", False)

    try:
        llm.eval()
        llm.config.use_cache = True

        attn = torch.ones(prefix_embeds.size()[:-1], dtype=torch.long, device=device)

        seqs = llm.generate(
            inputs_embeds=prefix_embeds,
            attention_mask=attn,
            max_new_tokens=int(max_new_tokens),
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            return_dict_in_generate=False,
        )

        seq = seqs[0]

        text = tokenizer.decode(seq, skip_special_tokens=True)

        if "Answer:" in text:
            text = text.rsplit("Answer:", 1)[-1]

        return text.strip()

    finally:
        llm.config.use_cache = orig_use_cache
        if was_training:
            llm.train()
def sum_logp_ids_from_prefix_embeds(llm, prefix_embeds, answer_ids):
    dev = prefix_embeds.device
    emb = llm.get_input_embeddings()
    ans_embeds = emb(answer_ids.to(dev))

    full = torch.cat([prefix_embeds, ans_embeds], dim=1)
    attn = torch.ones(full.size()[:-1], dtype=torch.long, device=dev)

    out = llm(inputs_embeds=full, attention_mask=attn, use_cache=False)
    logits = out.logits

    Lp = prefix_embeds.size(1)
    La = answer_ids.size(1)
    start = Lp - 1
    slice_logits = logits[:, start:start + La, :]

    assert prefix_embeds.size(0) == 1 and answer_ids.size(0) == 1

    log_probs = F.log_softmax(slice_logits, dim=-1)
    gathered = log_probs.gather(-1, answer_ids.to(dev).unsqueeze(-1)).squeeze(-1)
    return gathered.sum()


def tokenize_text_to_ids(tokenizer, llm, text, max_len):
    dev = get_llm_embed_device(llm)
    return tokenizer(
        text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_len,
        return_tensors="pt"
    ).input_ids.to(dev)
@torch.no_grad()
def build_plain_weighted_prefixes(
    args, sample, retriever, triple_proj, enhanced_prompt, llm_policy, llm_ref, tokenizer, device, bridge
):
    sys_prompt_text = get_system_prompt()
    llm_dtype = next(llm_policy.parameters()).dtype

    emb_pol, kg_start_pol, kg_end_pol, ans_lead_pol = precompute_static_embeds_for_llm(llm_policy, tokenizer)
    emb_ref, kg_start_ref, kg_end_ref, ans_lead_ref = precompute_static_embeds_for_llm(llm_ref, tokenizer)

    (h_id_tensor, r_id_tensor, t_id_tensor, q_emb,
     entity_embs, num_non_text_entities, relation_embs, topic_entity_one_hot,
     target_triple_probs, _) = prepare_sample(device, sample)

    q_emb = q_emb.to(device=device)
    entity_embs = entity_embs.to(device=device)
    relation_embs = relation_embs.to(device=device)
    if torch.is_floating_point(topic_entity_one_hot):
        topic_entity_one_hot = topic_entity_one_hot.to(device=device)

    intent_embs, _, _ = bridge.select(q_emb)
    if intent_embs is not None:
        intent_embs = intent_embs.to(device=device)

    logits_TI, entity_features = retriever(
        h_id_tensor, r_id_tensor, t_id_tensor, q_emb,
        entity_embs, num_non_text_entities,
        relation_embs, topic_entity_one_hot,
        external_intents=intent_embs,
        return_entity_features=True
    )

    T, I = logits_TI.shape
    k_each = get_per_intent_quota(I, args.per_intent_total)

    intent_masks = per_intent_topk_no_noise(logits_TI, k_each).to(dtype=logits_TI.dtype)
    s_sum = intent_masks.sum(dim=1)

    h_embs = entity_features[h_id_tensor]
    r_embs = relation_embs[r_id_tensor]
    t_embs = entity_features[t_id_tensor]
    triple_inputs = torch.cat([h_embs, r_embs, t_embs], dim=1)
    triple_embeds = triple_proj(triple_inputs)
    triple_embeds = triple_embeds.to(dtype=llm_dtype)
    triple_embeds = F.normalize(triple_embeds, p=2, dim=1)

    mask = compute_emphasis_mask(
        s_sum=s_sum, I=I, beta=args.emphasis_beta, mode=args.emphasis_mode,
        dtype=llm_dtype, device=device
    )
    weighted_structural = triple_embeds * mask.unsqueeze(-1)

    if args.use_consensus_bias:
        bias_input = s_sum.unsqueeze(-1)
        bias_vecs = enhanced_prompt.overlap_encoder(bias_input)
        bias_vecs = F.normalize(bias_vecs, p=2, dim=1).to(dtype=llm_dtype)
        weighted_structural = weighted_structural + bias_vecs

    sel_indices = torch.nonzero(s_sum > 0, as_tuple=True)[0]
    if sel_indices.numel() == 0:
        sel_indices = torch.topk(mask, k=1).indices
    fixed_total = args.fixed_total_test if getattr(args, "fixed_total_test", 0) > 0 else None

    if fixed_total is not None and fixed_total > 0:
        target_count = int(fixed_total)

        if sel_indices.numel() < target_count:
            num_needed = target_count - sel_indices.numel()

            all_indices = torch.arange(T, device=device)
            already_selected = torch.zeros(T, dtype=torch.bool, device=device)
            already_selected[sel_indices] = True
            remaining_indices = all_indices[~already_selected]

            if remaining_indices.numel() > 0:
                remaining_logits = logits_TI[remaining_indices].max(dim=1)[0]
                _, topk_in_remaining = torch.topk(
                    remaining_logits,
                    k=min(num_needed, remaining_indices.numel()),
                    largest=True
                )
                additional_indices = remaining_indices[topk_in_remaining]
                sel_indices = torch.cat([sel_indices, additional_indices])

        elif sel_indices.numel() > target_count:
            selected_masks = mask[sel_indices]
            _, topk_in_selected = torch.topk(
                selected_masks,
                k=target_count,
                largest=True
            )
            sel_indices = sel_indices[topk_in_selected]

    if sel_indices.numel() == 0:
        sel_indices = torch.topk(mask, k=1).indices

    selected_s_sum = s_sum[sel_indices]
    selected_mask_w = mask[sel_indices]
    selected_struct_w = weighted_structural[sel_indices]
    selected_struct_p = triple_embeds[sel_indices]
    selected_mask_p = torch.ones_like(selected_mask_w)

    entity_list = sample["text_entity_list"] + sample["non_text_entity_list"]

    facts_w, is_header_w, mapping_w = create_fact_texts_with_markers_v2(
        entity_list, sample, sel_indices, selected_s_sum
    )


    facts_p = create_fact_texts_without_markers(entity_list, sample, sel_indices)
    is_header_p = [False] * len(facts_p)
    mapping_p = list(range(len(facts_p)))

    neural_w_pol = enhanced_prompt(
        selected_struct_w, facts_w, selected_mask_w,
        tokenizer, llm_policy, device,
        is_header_list=is_header_w, triple_mapping=mapping_w
    )
    neural_p_pol = enhanced_prompt(
        selected_struct_p, facts_p, selected_mask_p,
        tokenizer, llm_policy, device,
        is_header_list=is_header_p, triple_mapping=mapping_p
    )

    neural_w_ref = enhanced_prompt(
        selected_struct_w, facts_w, selected_mask_w,
        tokenizer, llm_ref, device,
        is_header_list=is_header_w, triple_mapping=mapping_w
    )
    neural_p_ref = enhanced_prompt(
        selected_struct_p, facts_p, selected_mask_p,
        tokenizer, llm_ref, device,
        is_header_list=is_header_p, triple_mapping=mapping_p
    )

    qtext = sample["question"].strip()

    prefix_w_pol = build_prefix_embeds(llm_policy, tokenizer, sys_prompt_text, qtext, cot_prompt,
                                       emb_pol, kg_start_pol, kg_end_pol, ans_lead_pol, neural_w_pol)
    prefix_p_pol = build_prefix_embeds(llm_policy, tokenizer, sys_prompt_text, qtext, cot_prompt,
                                       emb_pol, kg_start_pol, kg_end_pol, ans_lead_pol, neural_p_pol)
    prefix_w_ref = build_prefix_embeds(llm_ref, tokenizer, sys_prompt_text, qtext, cot_prompt,
                                       emb_ref, kg_start_ref, kg_end_ref, ans_lead_ref, neural_w_ref)
    prefix_p_ref = build_prefix_embeds(llm_ref, tokenizer, sys_prompt_text, qtext, cot_prompt,
                                       emb_ref, kg_start_ref, kg_end_ref, ans_lead_ref, neural_p_ref)

    gold_list = [a for a in sample.get("a_entity", []) if isinstance(a, str) and a.strip()]
    if not gold_list:
        gold_list = ["not available"]
    gold_text = "\n".join([f"ans: {a}" for a in gold_list]) + tokenizer.eos_token

    debug = {"facts": facts_w[:20], "selected_s_sum": selected_s_sum.detach().cpu().tolist(),
             "num_selected": int(sel_indices.numel()), "num_triples": int(T), "num_intents": int(I)}

    return prefix_w_pol, prefix_p_pol, prefix_w_ref, prefix_p_ref, gold_list, gold_text, debug
def dpo_score_simple_hit(pred_text, gold_list):
    return compute_hit_score(pred_text, gold_list)

def compute_dpo_loss_gold(policy, ref, tokenizer, prefix_chosen_pol, prefix_rej_pol,
                          prefix_chosen_ref, prefix_rej_ref, gold_text, beta, max_len):
    gold_ids_pol = tokenize_text_to_ids(tokenizer, policy, gold_text, max_len)
    gold_ids_ref = tokenize_text_to_ids(tokenizer, ref, gold_text, max_len)

    with amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        lp_t_pos = sum_logp_ids_from_prefix_embeds(policy, prefix_chosen_pol, gold_ids_pol)
        lp_t_neg = sum_logp_ids_from_prefix_embeds(policy, prefix_rej_pol, gold_ids_pol)

    with torch.no_grad(), amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        lp_r_pos = sum_logp_ids_from_prefix_embeds(ref, prefix_chosen_ref, gold_ids_ref)
        lp_r_neg = sum_logp_ids_from_prefix_embeds(ref, prefix_rej_ref, gold_ids_ref)

    delta = (lp_t_pos - lp_t_neg) - (lp_r_pos - lp_r_neg)
    with amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        return -F.logsigmoid(beta * delta)

def compute_sft_loss(policy, tokenizer, prefix_pol, gold_text, max_len):
    gold_ids = tokenize_text_to_ids(tokenizer, policy, gold_text, max_len)

    emb = policy.get_input_embeddings()
    gold_embeds = emb(gold_ids)

    full = torch.cat([prefix_pol, gold_embeds], dim=1)
    attn = torch.ones(full.size()[:-1], dtype=torch.long, device=full.device)

    labels = torch.full((1, full.size(1)), -100, device=full.device, dtype=torch.long)
    start = prefix_pol.size(1)
    labels[0, start:start + gold_ids.size(1)] = gold_ids[0]

    out = policy(inputs_embeds=full, attention_mask=attn, labels=labels, use_cache=False)
    return out.loss


def run_adaptive_dpo_stage(
    args,
    train_loader,
    retriever,
    triple_proj,
    enhanced_prompt,
    bridge,
    policy_llm,
    ref_llm,
    tokenizer,
    device,
    best_loss_dir,
):

    import os, json
    from pathlib import Path
    import torch
    from torch import amp
    from torch.optim import AdamW
    from tqdm import tqdm

    print("\n" + "=" * 80)
    print("Starting Adaptive DPO stage")
    print("=" * 80)

    for name, module in [
        ("Retriever", retriever),
        ("Triple Projector", triple_proj),
        ("Enhanced Prompt", enhanced_prompt),
        ("Intent Selector", bridge.selector.wae),
    ]:
        module.eval()
        for p in module.parameters():
            p.requires_grad = False
        print(f"  {name}: frozen")

    policy_llm.train()
    policy_llm.config.use_cache = False

    ref_llm.eval()
    ref_llm.config.use_cache = False
    for p in ref_llm.parameters():
        p.requires_grad = False

    dpo_stats_path = os.path.join(args.save_dir, "adpo_stats.jsonl")
    dpo_debug_path = os.path.join(args.save_dir, "adpo_debug_cases.jsonl")
    for path in [dpo_stats_path, dpo_debug_path]:
        if os.path.exists(path):
            os.remove(path)

    print(f"\n[Logging]\n  Stats: {dpo_stats_path}\n  Debug: {dpo_debug_path}")

    opt = AdamW(
        [{"params": [p for p in policy_llm.parameters() if p.requires_grad], "lr": args.lr_llm}],
        weight_decay=0.001,
    )
    gas = max(1, int(getattr(args, "gradient_accumulation_steps", 1)))

    beta = float(getattr(args, "dpo_beta", 0.1))
    sft_w = float(getattr(args, "dpo_sft_weight", 1.0))

    skip_ties = bool(getattr(args, "dpo_skip_ties", True))
    tau_f1 = float(getattr(args, "dpo_tau_f1", 0.02))
    tau_logp = float(getattr(args, "dpo_tau_logp", 2.0))

    max_steps = int(getattr(args, "dpo_max_steps", 0))
    debug_left = int(getattr(args, "dpo_debug_n", 10))

    margin = float(getattr(args, "dpo_margin", 0.02))
    plain_sft_scale = float(getattr(args, "dpo_plain_sft_scale", 0.5))
    tie_sft_scale = float(getattr(args, "dpo_tie_sft_scale", 0.1))

    print("\n[DPO Hyperparameters]")
    print(f"  beta={beta}")
    print(f"  sft_weight={sft_w}")
    print(f"  margin={margin}")
    print(f"  plain_sft_scale={plain_sft_scale}")
    print(f"  tie_sft_scale={tie_sft_scale}")
    print(f"  skip_ties={skip_ties} (tau_f1={tau_f1}, tau_logp={tau_logp})")
    print(f"  gas={gas}")
    print(f"  max_steps={max_steps if max_steps > 0 else 'All'}")

    for ep in range(int(getattr(args, "dpo_epochs", 1))):
        print("\n" + "=" * 80)
        print(f"DPO epoch {ep + 1}/{args.dpo_epochs}")
        print("=" * 80)

        opt.zero_grad(set_to_none=True)
        step_accum = 0

        stats = {
            "epoch": ep + 1,
            "total": 0,
            "updates": 0,
            "skipped_ties": 0,

            "w_better": 0,
            "p_better": 0,

            "avg_score_w_sum": 0.0,
            "avg_score_p_sum": 0.0,

            "avg_logp_diff_sum": 0.0,
            "dpo_loss_sum": 0.0,
            "sft_loss_sum": 0.0,
            "total_loss_sum": 0.0,
        }

        pbar = tqdm(train_loader, desc=f"AdaptiveDPO ep{ep+1}")

        for step, sample in enumerate(pbar):
            if max_steps > 0 and step >= max_steps:
                break

            stats["total"] += 1
            qtext = sample.get("question", "")

            with torch.no_grad():
                pw_pol, pp_pol, pw_ref, pp_ref, gold_list, gold_text, debug_info = build_plain_weighted_prefixes(
                    args, sample, retriever, triple_proj, enhanced_prompt,
                    policy_llm, ref_llm, tokenizer, device, bridge
                )

            with torch.no_grad():
                ans_w = greedy_generate_from_prefix(policy_llm, tokenizer, pw_pol, args.dpo_eval_max_new_tokens)
                ans_p = greedy_generate_from_prefix(policy_llm, tokenizer, pp_pol, args.dpo_eval_max_new_tokens)

            score_w = float(f1_any_score_scoring(ans_w, gold_list, qtext))
            score_p = float(f1_any_score_scoring(ans_p, gold_list, qtext))
            stats["avg_score_w_sum"] += score_w
            stats["avg_score_p_sum"] += score_p

            if score_w > score_p:
                stats["w_better"] += 1
            elif score_p > score_w:
                stats["p_better"] += 1

            score_diff = score_w - score_p

            logp_diff = None
            if abs(score_diff) <= tau_f1:
                if skip_ties:
                    gold_ids_pol = tokenize_text_to_ids(tokenizer, policy_llm, gold_text, args.dpo_logp_max_len)
                    with torch.no_grad(), amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                        lp_w = sum_logp_ids_from_prefix_embeds(policy_llm, pw_pol, gold_ids_pol)
                        lp_p = sum_logp_ids_from_prefix_embeds(policy_llm, pp_pol, gold_ids_pol)
                    logp_diff = float((lp_w - lp_p).item())
                    stats["avg_logp_diff_sum"] += logp_diff

                    if abs(logp_diff) <= tau_logp:
                        stats["skipped_ties"] += 1
                        pbar.set_postfix({"upd": stats["updates"], "skip": stats["skipped_ties"]})
                        continue

                dpo_loss = (pw_pol.sum() * 0.0)
                sft_loss = compute_sft_loss(policy_llm, tokenizer, pw_pol, gold_text, args.dpo_sft_max_len)
                total_loss = tie_sft_scale * sft_loss
                decision = "tie_sft"

            elif score_diff < -margin:
                dpo_loss = (pw_pol.sum() * 0.0)
                sft_loss = compute_sft_loss(policy_llm, tokenizer, pw_pol, gold_text, args.dpo_sft_max_len)
                total_loss = plain_sft_scale * sft_loss
                decision = "plain_better_sft"

            else:
                dpo_loss = compute_dpo_loss_gold(
                    policy_llm, ref_llm, tokenizer,
                    prefix_chosen_pol=pw_pol,
                    prefix_rej_pol=pp_pol,
                    prefix_chosen_ref=pw_ref,
                    prefix_rej_ref=pp_ref,
                    gold_text=gold_text,
                    beta=beta,
                    max_len=args.dpo_logp_max_len,
                )
                sft_loss = compute_sft_loss(policy_llm, tokenizer, pw_pol, gold_text, args.dpo_sft_max_len)
                total_loss = dpo_loss + (sft_w * sft_loss)
                decision = "weighted_dpo"

            stats["updates"] += 1
            stats["dpo_loss_sum"] += float(dpo_loss.item()) if torch.is_tensor(dpo_loss) else 0.0
            stats["sft_loss_sum"] += float(sft_loss.item())
            stats["total_loss_sum"] += float(total_loss.item())

            (total_loss / gas).backward()
            step_accum += 1

            if debug_left > 0:
                debug_left -= 1
                rec = {
                    "epoch": ep + 1,
                    "step": step,
                    "decision": decision,
                    "question": qtext,
                    "gold": gold_list,
                    "answer_weighted": ans_w,
                    "answer_plain": ans_p,
                    "score_weighted": score_w,
                    "score_plain": score_p,
                    "logp_diff": logp_diff,
                    "dpo_loss": float(dpo_loss.item()) if torch.is_tensor(dpo_loss) else 0.0,
                    "sft_loss": float(sft_loss.item()),
                    "total_loss": float(total_loss.item()),
                }
                with open(dpo_debug_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            if step_accum % gas == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in policy_llm.parameters() if p.requires_grad], 1.0
                )
                opt.step()
                opt.zero_grad(set_to_none=True)
                step_accum = 0

            pbar.set_postfix({"upd": stats["updates"], "skip": stats["skipped_ties"], "w>p": stats["w_better"]})

        if step_accum > 0:
            torch.nn.utils.clip_grad_norm_(
                [p for p in policy_llm.parameters() if p.requires_grad], 1.0
            )
            opt.step()
            opt.zero_grad(set_to_none=True)

        total_n = max(1, stats["total"])
        upd_n = max(1, stats["updates"])
        summary = {
            "epoch": ep + 1,
            "total_samples": stats["total"],
            "updates": stats["updates"],
            "skipped_ties": stats["skipped_ties"],
            "w_better_rate": stats["w_better"] / total_n,
            "p_better_rate": stats["p_better"] / total_n,
            "avg_score_weighted": stats["avg_score_w_sum"] / total_n,
            "avg_score_plain": stats["avg_score_p_sum"] / total_n,
            "avg_logp_diff": stats["avg_logp_diff_sum"] / total_n,
            "avg_total_loss": stats["total_loss_sum"] / upd_n,
        }

        print("\n" + "=" * 80)
        print(f"Epoch {ep + 1} summary (Adaptive DPO)")
        print("=" * 80)
        for k, v in summary.items():
            print(f"{k}: {v:.6f}" if isinstance(v, float) else f"{k}: {v}")
        print("=" * 80)

        with open(dpo_stats_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(summary, ensure_ascii=False) + "\n")

    dpo_dir = os.path.join(args.save_dir, "dpo_final")
    Path(dpo_dir).mkdir(parents=True, exist_ok=True)
    lora_path = os.path.join(dpo_dir, "lora_dpo")
    policy_llm.save_pretrained(lora_path)

    print("\n" + "=" * 80)
    print("Saved Adaptive DPO model")
    print("=" * 80)
    print(f"LoRA weights: {lora_path}")
    print(f"Stats log: {dpo_stats_path}")
    print(f"Debug log: {dpo_debug_path}")
    print("=" * 80 + "\n")


def compute_emphasis_mask(
    s_sum,
    I,
    beta,
    mode="all",
    dtype=None,
    device=None,
):
    I_den = max(1, int(I))
    s = s_sum.float()

    if mode == "all":
        mask = 1.0 + beta * (s / I_den)

    elif mode == "consensus":
        mask = 1.0 + beta * torch.relu(s - 1.0) / I_den

    else:
        raise ValueError(f"Unknown emphasis_mode: {mode}")

    if dtype is not None:
        mask = mask.to(dtype=dtype)
    if device is not None:
        mask = mask.to(device=device)

    return mask

def compute_retriever_losses(args, logits_TI, target_triple_probs):
    target = target_triple_probs.to(device=logits_TI.device, dtype=logits_TI.dtype)

    bce = focal_loss_with_pos_weight(logits_TI, target, alpha=0.75, gamma=1.0)
    rank_loss = ranking_loss_vectorized(logits_TI, target, margin=2.0)
    decorr = 0
    if args.use_pattern_div:
        scores_IT = logits_TI.transpose(0, 1)

        pos_mask_T = (target > 0.5) if args.pattern_use_pos_mask else None
        p_loss = pattern_diversity_loss_intent(
            scores_IT,
            k=args.pattern_k,
            temperature=args.pattern_temp,
            positive_mask_T=pos_mask_T,
            cap=args.pattern_cap
        )
    else:
        p_loss = logits_TI.sum() * 0.0

    ret_loss = bce + args.rank_weight * rank_loss
    div_loss = args.diversity_weight * decorr + args.pattern_div_weight * p_loss
    return ret_loss, div_loss
def bernoulli_gumbel_softmax(logits_TI, tau=1.0, eps=1e-8):
    two_class = torch.stack([F.logsigmoid(logits_TI), F.logsigmoid(-logits_TI)], dim=-1)
    u = torch.rand_like(two_class).clamp(eps, 1 - eps)
    eta = -torch.log(-torch.log(u))
    z_soft = F.softmax((two_class + eta) / float(tau), dim=-1)
    return z_soft[..., 0]


def bernoulli_topk_ste_mask(logits_TI, k, tau=1.0):
    if logits_TI.dim() == 1:
        logits_TI = logits_TI.unsqueeze(1)

    T, I = logits_TI.shape
    k_eff = min(int(k), int(T))
    if k_eff <= 0:
        return torch.zeros_like(logits_TI)

    m_soft = bernoulli_gumbel_softmax(logits_TI, tau=tau)
    topk_idx = torch.topk(m_soft, k_eff, dim=0).indices
    m_hard = torch.zeros_like(m_soft)
    m_hard.scatter_(0, topk_idx, 1.0)
    return m_hard + m_soft - m_soft.detach()

def per_intent_topk_no_noise(logits_TI, k_each):
    T, I = logits_TI.shape
    k_eff = min(int(k_each), int(T))
    _, idx = torch.topk(logits_TI, k_eff, dim=0)
    mask = torch.zeros_like(logits_TI)
    mask.scatter_(0, idx, 1.0)
    return mask

def get_per_intent_quota(num_intents, per_intent_total):
    I = max(1, int(num_intents))
    return max(1, int(per_intent_total) // I)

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

        embed_dev = embedding_layer.weight.device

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
                ids = cached_tokenize_header(txt, tokenizer).squeeze(0)
            else:
                ids = tokenize_no_cache(txt, tokenizer)

            ids_list.append(ids)
            lens.append(ids.numel())

        if len(ids_list) == 0:
            return torch.empty((1, 0, self.hidden_dim), device=embed_dev, dtype=llm_dtype)

        all_ids_1d = torch.cat(ids_list, dim=0).to(device=embed_dev, dtype=torch.long)
        all_emb_1d = embedding_layer.weight.index_select(0, all_ids_1d).to(dtype=llm_dtype)

        embeds_list = []
        offset = 0
        for L in lens:
            embeds_list.append(all_emb_1d[offset:offset + L])
            offset += L

        prompt_blocks = []
        for k_idx in range(len(structured_facts)):
            is_header = is_header_list[k_idx] if is_header_list else False
            text_embeds = embeds_list[k_idx]

            if is_header:
                prompt_blocks.append(text_embeds)
            else:
                actual_k = triple_mapping_dict.get(k_idx, k_idx)
                if actual_k is None or actual_k >= K:
                    continue

                struct_token = selected_structural[actual_k].to(device=embed_dev, dtype=llm_dtype)
                mask_value = selected_mask_values[actual_k].to(device=embed_dev, dtype=llm_dtype)

                text_embeds = text_embeds * mask_value

                block = torch.cat([struct_token.unsqueeze(0), text_embeds], dim=0)
                prompt_blocks.append(block)

        neural_prompt = torch.cat(prompt_blocks, dim=0).unsqueeze(0).to(device=embed_dev, dtype=llm_dtype)
        return neural_prompt

def to_llm(x, llm):
    p = next(llm.parameters())
    return x.to(device=p.device, dtype=p.dtype)

def extract_ans_lines(text: str):
    lines = [ln.strip() for ln in text.splitlines()]
    outs = []
    for ln in lines:
        if ln.lower().startswith("ans:"):
            outs.append(ln[len("ans:"):].strip())
    if not outs and text.strip():
        outs = [text.strip()]
    return outs

def normalize_answer(text):
    text = text.lower().strip()
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s]', '', text)
    return text

def compute_hit_score(prediction_text, ground_truth_list):
    pred_answers = extract_ans_lines(prediction_text)
    if len(pred_answers) == 0:
        return 0.0
    pred_set = {normalize_answer(a) for a in pred_answers}
    gold_set = {normalize_answer(a) for a in ground_truth_list}
    if len(pred_set & gold_set) > 0:
        return 1.0
    return 0.0

cot_prompt = (
    'Format your above answers by listing each answer on a separate line, '
    'starting with the prefix "ans:".'
)


def create_fact_texts_with_markers_v2(
    entity_list,
    sample,
    sel_indices,
    overlap_cnt,
):
    from collections import defaultdict

    groups = defaultdict(list)
    for k_idx, j in enumerate(sel_indices.tolist()):
        cnt = int(overlap_cnt[k_idx].item())
        groups[cnt].append((k_idx, j))

    facts = []
    is_header = []
    triple_mapping = []

    for cnt in sorted([c for c in groups if c >= 2], reverse=True):

        stars = "*" * cnt

        if cnt == 2:
            desc = "Medium confidence facts (supported by 2 intents)"
        else:
            desc = f"High confidence facts (supported by {cnt} intents)"

        marker = f"{stars} {desc}"

        facts.append(marker)
        is_header.append(True)
        triple_mapping.append(None)

        for k_idx, j in groups[cnt]:
            h_ent = entity_list[sample['h_id_list'][j]]
            rel = sample['relation_list'][sample['r_id_list'][j]]
            t_ent = entity_list[sample['t_id_list'][j]]

            facts.append(f"({h_ent}, {rel}, {t_ent})")
            is_header.append(False)
            triple_mapping.append(k_idx)

    if 1 in groups:
        marker = "* Additional facts (supported by 1 intent)"
        facts.append(marker)
        is_header.append(True)
        triple_mapping.append(None)

        for k_idx, j in groups[1]:
            h_ent = entity_list[sample['h_id_list'][j]]
            rel = sample['relation_list'][sample['r_id_list'][j]]
            t_ent = entity_list[sample['t_id_list'][j]]

            facts.append(f"({h_ent}, {rel}, {t_ent})")
            is_header.append(False)
            triple_mapping.append(k_idx)

    return facts, is_header, triple_mapping

def create_fact_texts_without_markers(entity_list, sample, sel_indices):
    fact_texts = []
    for j in sel_indices.tolist():
        h_ent = entity_list[sample['h_id_list'][j]]
        rel = sample['relation_list'][sample['r_id_list'][j]]
        t_ent = entity_list[sample['t_id_list'][j]]
        fact_texts.append(f"({h_ent}, {rel}, {t_ent})")
    return fact_texts

def get_system_prompt():
    return (
        "Answer the question using ONLY the triplets in the Knowledge section.\n"
        "Facts are grouped by confidence based on multi-intent consensus.\n"
        "The number of '*' indicates how many intents selected the fact "
        "(more '*' means higher confidence).\n"
        "Facts supported by two or more intents are generally more reliable, "
        "but relevance to the question is most important.\n"
        "If the answer is not supported by the triplets, output: ans: not available.\n"
        "Please return all possible answers supported by the triplets as a list, "
        "each with prefix 'ans:'."
    )


@torch.no_grad()
def run_inference_core(
    args,
    dataloader,
    retriever,
    triple_proj,
    enhanced_prompt_module,
    llm,
    tokenizer,
    device,
    bridge,
    split="val",
    max_samples=None,
    fixed_total=None,
    save_predictions=False,
    save_path=None,
):

    retriever.eval()
    triple_proj.eval()
    enhanced_prompt_module.eval()
    llm.eval()
    llm_dtype = next(llm.parameters()).dtype

    retriever.to(device)
    triple_proj.to(device)
    enhanced_prompt_module.to(device)
    if hasattr(llm, "config"):
        prev_cache = getattr(llm.config, 'use_cache', False)
        llm.config.use_cache = True
    else:
        prev_cache = None

    sys_prompt_text = get_system_prompt()

    ans_lead_ids = tokenizer("Answer:\n", add_special_tokens=False,
                             return_tensors='pt').input_ids.to(device)
    ans_lead_embeds = llm.get_input_embeddings()(ans_lead_ids)
    kg_start = "\n\nKnowledge (sorted by importance):\n"
    kg_end = "\n\n"
    kg_start_embeds = llm.get_input_embeddings()(
        tokenizer(kg_start, add_special_tokens=False,
                    return_tensors='pt').input_ids.to(device)
    )
    kg_end_embeds = llm.get_input_embeddings()(
        tokenizer(kg_end, add_special_tokens=False,
                    return_tensors='pt').input_ids.to(device)
    )
    results = []
    aggregate = {
        "hit": [],
        "gold_recall": [],
        "num_selected": [],
        "num_triples": [],
        "num_intents": [],
    }

    if max_samples is None:
        total_iter = len(dataloader)
    else:
        total_iter = min(max_samples, len(dataloader))

    for idx, sample in enumerate(tqdm(dataloader, desc=f"{split}-inference")):
        if idx >= total_iter:
            break

        (h_id_tensor, r_id_tensor, t_id_tensor, q_emb,
         entity_embs, num_non_text_entities,
         relation_embs, topic_entity_one_hot,
         target_triple_probs, _) = prepare_sample(device, sample)

        q_emb = q_emb.to(device=device)
        entity_embs = entity_embs.to(device=device)
        relation_embs = relation_embs.to(device=device)
        if torch.is_floating_point(topic_entity_one_hot):
            topic_entity_one_hot = topic_entity_one_hot.to(device=device)

        intent_embs, _, _ = bridge.select(q_emb)
        if intent_embs is not None:
            intent_embs = intent_embs.to(device=device)
        logits_TI, entity_features = retriever(
            h_id_tensor, r_id_tensor, t_id_tensor,
            q_emb, entity_embs,
            num_non_text_entities, relation_embs,
            topic_entity_one_hot,
            external_intents=intent_embs,
            return_entity_features=True
        )

        T, I = logits_TI.shape
        k_each = get_per_intent_quota(I, args.per_intent_total)

        intent_masks = per_intent_topk_no_noise(logits_TI, k_each).to(dtype=logits_TI.dtype)
        s_sum = intent_masks.sum(dim=1)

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

        if fixed_total is not None and fixed_total > 0:
            target_count = fixed_total

            if sel_indices.numel() < target_count:
                num_needed = target_count - sel_indices.numel()
                all_indices = torch.arange(T, device=device)
                already_selected = torch.zeros(T, dtype=torch.bool, device=device)
                already_selected[sel_indices] = True
                remaining_indices = all_indices[~already_selected]

                if remaining_indices.numel() > 0:
                    remaining_logits = logits_TI[remaining_indices].max(dim=1)[0]
                    _, topk_in_remaining = torch.topk(
                        remaining_logits,
                        k=min(num_needed, remaining_indices.numel()),
                        largest=True
                    )
                    additional_indices = remaining_indices[topk_in_remaining]
                    sel_indices = torch.cat([sel_indices, additional_indices])

            elif sel_indices.numel() > target_count:
                selected_masks = mask[sel_indices]
                _, topk_in_selected = torch.topk(
                    selected_masks,
                    k=target_count,
                    largest=True
                )
                sel_indices = sel_indices[topk_in_selected]

        if sel_indices.numel() == 0:
            sel_indices = torch.topk(mask, k=1).indices

        selected_structural = weighted_structural[sel_indices]
        selected_mask_values = mask[sel_indices]
        selected_s_sum = s_sum[sel_indices]

        entity_list = sample['text_entity_list'] + sample['non_text_entity_list']
        structured_facts, is_header_list, triple_mapping = create_fact_texts_with_markers_v2(
            entity_list, sample, sel_indices,
            selected_s_sum,
        )

        neural_prompt = enhanced_prompt_module(
            selected_structural,
            structured_facts,
            selected_mask_values,
            tokenizer, llm, device,
            is_header_list=is_header_list,
            triple_mapping=triple_mapping
        )

        qtext = sample['question'].strip()
        if not qtext.endswith("?"):
            qtext += "?"

        messages = [
            {"role": "system", "content": sys_prompt_text},
            {"role": "user", "content": f"Question:\n{qtext}\n{cot_prompt}"},
        ]

        chat_ids = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors='pt'
        ).to(device)
        chat_embeds = llm.get_input_embeddings()(chat_ids)
        prompt_embeds = torch.cat([
            chat_embeds, kg_start_embeds, neural_prompt,
            kg_end_embeds, ans_lead_embeds
        ], dim=1)

        attn_mask = torch.ones(prompt_embeds.size()[:-1],
                               dtype=torch.long, device=prompt_embeds.device)

        gen_out = llm.generate(
            inputs_embeds=prompt_embeds,
            attention_mask=attn_mask,
            max_new_tokens=args.gen_max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            return_dict_in_generate=True
        )

        text_full = tokenizer.decode(gen_out.sequences[0], skip_special_tokens=True)
        preds = extract_ans_lines(text_full)

        ground_truth = [a for a in sample.get('a_entity', []) if isinstance(a, str)]
        hit = compute_hit_score(text_full, ground_truth)

        gold_inds = torch.where(target_triple_probs.to(device) > 0.5)[0]
        retrieved = len(set(sel_indices.tolist()) & set(gold_inds.tolist()))
        gold_recall = retrieved / max(1, len(gold_inds))

        result_item = {
            "id": sample.get("id", None),
            "question": qtext,
            "prediction": [f"ans: {p}" for p in preds],
            "ground_truth": ground_truth,
            "num_selected": int(sel_indices.numel()),
            "num_triples": int(T),
            "num_intents": int(I),
            "hit": float(hit),
            "gold_recall": float(gold_recall),
        }
        results.append(result_item)

        aggregate["hit"].append(hit)
        aggregate["gold_recall"].append(gold_recall)
        aggregate["num_selected"].append(sel_indices.numel())
        aggregate["num_triples"].append(T)
        aggregate["num_intents"].append(I)

    summary = {
        "hit_rate": float(np.mean(aggregate["hit"])) if aggregate["hit"] else 0.0,
        "avg_gold_recall": float(np.mean(aggregate["gold_recall"])) if aggregate["gold_recall"] else 0.0,
        "avg_num_selected": float(np.mean(aggregate["num_selected"])) if aggregate["num_selected"] else 0.0,
        "avg_num_triples": float(np.mean(aggregate["num_triples"])) if aggregate["num_triples"] else 0.0,
        "avg_num_intents": float(np.mean(aggregate["num_intents"])) if aggregate["num_intents"] else 0.0,
        "num_samples": len(results),
    }

    if save_predictions and save_path is not None:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[{split.upper()}] saved {len(results)} predictions to {save_path}")

    if prev_cache is not None and hasattr(llm, "config"):
        llm.config.use_cache = prev_cache

    return results, summary
@torch.no_grad()
def evaluate_epoch_quality(
    args, dataloader, retriever, triple_proj, enhanced_prompt_module,
    llm, tokenizer, device, bridge, epoch, max_samples=50
):
    fixed_total = args.fixed_total_test if args.fixed_total_test > 0 else None

    results, summary = run_inference_core(
        args=args,
        dataloader=dataloader,
        retriever=retriever,
        triple_proj=triple_proj,
        enhanced_prompt_module=enhanced_prompt_module,
        llm=llm,
        tokenizer=tokenizer,
        device=device,
        bridge=bridge,
        split="val",
        max_samples=max_samples,
        fixed_total=fixed_total,
        save_predictions=False,
        save_path=None,
    )

    metrics = {
        "epoch": epoch,
        "samples": [],
        "aggregate": {"hit": []},
        "summary": summary,
    }

    for r in results:
        metrics["samples"].append({
            "question": r["question"],
            "ground_truth": r["ground_truth"],
            "prediction": r["prediction"],
            "hit": r["hit"],
            "gold_recall": r["gold_recall"],
            "num_selected": r["num_selected"],
        })
        metrics["aggregate"]["hit"].append(r["hit"])

    return metrics

@torch.no_grad()
def run_test_inference(
    args, dataloader, retriever, triple_proj, enhanced_prompt_module,
    llm, tokenizer, device, bridge
):
    fixed_total = args.fixed_total_test if args.fixed_total_test > 0 else None

    results, summary = run_inference_core(
        args=args,
        dataloader=dataloader,
        retriever=retriever,
        triple_proj=triple_proj,
        enhanced_prompt_module=enhanced_prompt_module,
        llm=llm,
        tokenizer=tokenizer,
        device=device,
        bridge=bridge,
        split="test",
        max_samples=None,
        fixed_total=fixed_total,
        save_predictions=True,
        save_path=args.test_output,
    )

    print(f"[TEST] hit_rate={summary['hit_rate']:.4f} | "
          f"gold_recall={summary['avg_gold_recall']:.4f} | "
          f"num_samples={summary['num_samples']}")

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
        'total_losses': []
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

        if mode == "train":
            intent_masks = bernoulli_topk_ste_mask(logits_TI, k_each, tau=0.5)
        else:
            intent_masks = per_intent_topk_no_noise(logits_TI, k_each)
        intent_masks = intent_masks.to(dtype=logits_TI.dtype)

        entity_list = sample["text_entity_list"] + sample["non_text_entity_list"]

        s_sum = intent_masks.sum(dim=1)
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

                    gold_embeds = to_llm(embedding_layer(gold_ids), llm)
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
def stage_args(dataset, stage):
    paths = get_paths(dataset)
    args = argparse.Namespace(
        dataset=dataset,
        config=paths["retriever_config"],
        model_name=LLM_NAME,
        seed=SEED,
        device="cuda:0",
        intent_run_dir=paths["intent_selector"],
        g_cache=paths["g_cache"],
        load_selector_from_retriever_ckpt=False,
        do_test=True,
    )
    vars(args).update(INTENT_SELECTION[dataset])
    vars(args).update(JOINT)
    vars(args).update({k: v for k, v in ADPO.items() if k != "lr_llm"})
    if stage == "joint":
        vars(args).update(
            retriever_ckpt=paths["retriever_ckpt"],
            load_from_joint=False,
            joint_dir="",
            use_adaptive_dpo=False,
            save_dir=paths["joint"],
            test_output=os.path.join(paths["joint"], "predictions.jsonl"),
        )
    else:
        vars(args).update(
            retriever_ckpt="",
            load_from_joint=True,
            joint_dir=paths["joint"],
            use_adaptive_dpo=True,
            epochs=0,
            lr_llm=ADPO["lr_llm"],
            save_dir=paths["adpo"],
            test_output=os.path.join(paths["adpo"], "predictions.jsonl"),
        )
    return args


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-d", "--dataset", required=True, choices=DATASETS)
    p.add_argument("--stage", default="all", choices=["all", "joint", "adpo"],
                   help="all: Stage 3 (joint) then Stage 4 (ADPO); joint: Stage 3 only; adpo: Stage 4 only")
    cli = p.parse_args()

    if cli.stage == "all":
        for stage in ("joint", "adpo"):
            subprocess.run([sys.executable, os.path.abspath(__file__), "-d", cli.dataset, "--stage", stage],
                           check=True)
    else:
        run(stage_args(cli.dataset, cli.stage))


def run(args):
    set_seed(args.seed)
    device = torch.device(args.device)

    pathlib.Path(args.save_dir).mkdir(parents=True, exist_ok=True)

    run_joint = (args.epochs > 0)

    default_best_loss_dir = os.path.join(args.save_dir, "best_loss")
    if run_joint:
        pathlib.Path(default_best_loss_dir).mkdir(parents=True, exist_ok=True)
    eval_log_path = os.path.join(args.save_dir, "epoch_evaluations.jsonl")

    if not run_joint:
        if not args.joint_dir:
            raise ValueError("With --epochs 0, pass the joint-training best_loss folder via --joint_dir.")
        best_loss_dir = args.joint_dir
        print(f"[INFO] epochs=0 => Joint training skipped. Using best_loss_dir={best_loss_dir}")
    else:
        best_loss_dir = default_best_loss_dir

    print(f"\n{'='*60}")
    print(f"[Processing Method] EMPHASIS-BASED")
    print(f"  Emphasis Beta:   {args.emphasis_beta}")
    print(f"  Consensus Bias:  {'ENABLED' if args.use_consensus_bias else 'DISABLED'}")
    print(f"  Adaptive DPO:    {'ENABLED' if args.use_adaptive_dpo else 'DISABLED'}")
    print(f"  Run Joint:       {run_joint}")
    print(f"  Best Loss Dir:   {best_loss_dir}")
    print(f"{'='*60}\n")

    config = load_yaml(args.config)
    retriever_cfg = config["retriever"].copy()
    emb_size = retriever_cfg["emb_size"]
    topic_pe = retriever_cfg.get("topic_pe", True)
    DDE_kwargs = {
        "num_rounds": retriever_cfg.get("num_rounds", 2),
        "num_reverse_rounds": retriever_cfg.get("num_reverse_rounds", 2),
    }
    max_intents = 4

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

    run_dir_path = None

    if args.load_from_joint:
        if not args.joint_dir:
            raise ValueError("--load_from_joint requires --joint_dir")

        print(f"\n{'='*60}")
        print(f"[INFO] Loading Joint Training checkpoint from {args.joint_dir}")
        print(f"{'='*60}")


        ckpt_dir = best_loss_dir
        if not os.path.exists(os.path.join(ckpt_dir, "retriever_best.pth")):
            alt = os.path.join(args.joint_dir, "best_loss")
            if os.path.exists(os.path.join(alt, "retriever_best.pth")):
                ckpt_dir = alt

        retriever_path = os.path.join(ckpt_dir, "retriever_best.pth")
        ckpt = torch.load(retriever_path, map_location="cpu")
        retriever.load_state_dict(ckpt["retriever_state_dict"], strict=False)

        saved_intent_run_dir = (ckpt.get("intent_run_dir") or "").strip()
        saved_g_cache = (ckpt.get("g_cache") or "").strip()
        if not saved_intent_run_dir and args.intent_run_dir:
            saved_intent_run_dir = args.intent_run_dir
        if not saved_g_cache and args.g_cache:
            saved_g_cache = args.g_cache

        proj_path = os.path.join(ckpt_dir, "triple_proj_best.pth")
        sd = torch.load(proj_path, map_location="cpu")
        triple_proj.load_state_dict(sd["triple_proj_state_dict"], strict=True)
        print("[INFO] Loaded triple_proj")

        prompt_path = os.path.join(ckpt_dir, "enhanced_prompt_best.pth")
        sd = torch.load(prompt_path, map_location="cpu")
        enhanced_prompt.load_state_dict(sd["enhanced_prompt_state_dict"], strict=True)
        print("[INFO] Loaded enhanced_prompt")

        lora_path = os.path.join(ckpt_dir, "lora_best")
        llm = PeftModel.from_pretrained(llm, lora_path)
        print("[INFO] Loaded LLM LoRA from checkpoint")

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
            ),
        )

        selector_path = os.path.join(ckpt_dir, "selector_best.pth")
        if os.path.exists(selector_path):
            sd = torch.load(selector_path, map_location="cpu")
            bridge.selector.wae.load_state_dict(sd["selector_state_dict"], strict=False)
            print("[INFO] Loaded selector")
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
            ),
        )
        if "selector_state_dict" in ckpt:
            bridge.selector.wae.load_state_dict(ckpt["selector_state_dict"], strict=False)

    else:
        if args.retriever_ckpt:
            sd = torch.load(args.retriever_ckpt, map_location="cpu")
            model_sd = sd.get("model_state_dict", sd)
            load_retriever_ignore_intent(retriever, model_sd)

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
            ),
        )

    bridge.selector.wae = bridge.selector.wae.to(device)
    bridge.G = bridge.G.to(device)
    if hasattr(bridge, "beta") and bridge.beta is not None:
        bridge.beta = bridge.beta.to(device)
    if hasattr(bridge, "T") and bridge.T is not None:
        bridge.T = bridge.T.to(device)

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
        val_ds,
        batch_size=1,
        shuffle=False,
        collate_fn=collate_joint_retriever_llm,
        pin_memory=True,
    )

    best_val_loss, best_loss_epoch = float("inf"), 0
    patience = 0

    if run_joint:
        param_groups = [
            {"params": retriever.parameters(), "lr": args.lr_retriever},
            {"params": triple_proj.parameters(), "lr": args.lr_projector},
            {"params": enhanced_prompt.parameters(), "lr": args.lr_prompt},
            {"params": bridge.selector.wae.parameters(), "lr": args.lr_selector},
            {"params": [p for p in llm.parameters() if p.requires_grad], "lr": args.lr_llm},
        ]
        optimizer = AdamW(param_groups, weight_decay=0.001)

        steps_per_epoch = max(1, len(train_loader) // max(1, args.gradient_accumulation_steps))
        total_steps = steps_per_epoch * args.epochs
        warmup_steps = max(1, int(0.15 * total_steps))
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )

        print(f"\n{'='*60}")
        print("[Training Mode] Joint Training (no DPO)")
        print(f"  - End-to-end retriever: {args.end_to_end}")
        print(f"  - Rho LLM: {args.rho_llm}")
        print(f"  - Rho Ret: {args.rho_ret}")
        print(f"{'='*60}\n")

        for ep in range(args.epochs):
            enable_e2e = args.end_to_end and (ep + 1) > args.freeze_retriever_epochs

            tr_loss, _ = run_epoch(
                args, train_loader, retriever, triple_proj, enhanced_prompt,
                llm, tok, optimizer, device,
                mode="train", bridge=bridge, epoch=ep + 1,
                enable_e2e=enable_e2e, scheduler=scheduler,
            )

            va_loss, _ = run_epoch(
                args, val_loader, retriever, triple_proj, enhanced_prompt,
                llm, tok, None, device,
                mode="val", bridge=bridge, epoch=ep + 1,
                enable_e2e=enable_e2e, scheduler=None,
            )

            with open(eval_log_path, "a") as f:
                f.write(json.dumps({
                    "epoch": ep + 1,
                    "train_loss": tr_loss,
                    "val_loss": va_loss,
                    "use_consensus_bias": args.use_consensus_bias,
                    "use_adaptive_dpo": args.use_adaptive_dpo,
                }) + "\n")

            print(f"[Epoch {ep+1}] Train {tr_loss:.4f} | Val {va_loss:.4f}")

            if va_loss < best_val_loss:
                best_val_loss, best_loss_epoch, patience = va_loss, ep + 1, 0
                Path(best_loss_dir).mkdir(parents=True, exist_ok=True)

                torch.save(
                    {
                        "epoch": best_loss_epoch,
                        "retriever_state_dict": retriever.state_dict(),
                        "best_val_loss": best_val_loss,
                        "config": config,
                        "intent_run_dir": str(run_dir_path) if run_dir_path else "",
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

                print(f"[BEST-LOSS] Saved @ epoch {best_loss_epoch} (val_loss={best_val_loss:.4f})")
            else:
                patience += 1
                print(f"[PATIENCE] {patience}/{args.patience}")
                if patience >= args.patience:
                    print("[EARLY STOP]")
                    break

        print(f"\n[Done] Best LOSS {best_val_loss:.4f} @ epoch {best_loss_epoch}")
    else:
        print("\n[INFO] Joint training skipped.")

    if args.use_adaptive_dpo:
        print(f"\n{'='*60}")
        print("[Training Mode] Adaptive DPO (LLM-only)")
        print(f"  - dpo_epochs: {args.dpo_epochs}")
        print(f"  - dpo_beta:   {args.dpo_beta}")
        print(f"  - sft_weight: {args.dpo_sft_weight}")
        print(f"{'='*60}\n")

        ckpt_dir = resolve_best_loss_dir(best_loss_dir)
        print(f"[DPO] Using ckpt_dir = {ckpt_dir}")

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

        for n, p in policy_llm.named_parameters():
            if "lora" in n.lower() or "adapter" in n.lower():
                p.requires_grad = True
            else:
                p.requires_grad = False

        trainable = sum(p.numel() for p in policy_llm.parameters() if p.requires_grad)
        print(f"[DPO] policy trainable params: {trainable:,}")
        assert trainable > 0

        bnb_ref = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        base_ref = AutoModelForCausalLM.from_pretrained(
            args.model_name,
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

    if args.do_test:

        def load_and_test(best_dir_to_use: str, tag: str, lora_subdir: str = "lora_best"):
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

            lora_dir = os.path.join(best_dir_to_use, lora_subdir)
            if not os.path.exists(lora_dir):
                raise FileNotFoundError(f"LoRA dir not found: {lora_dir}")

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
            llm_test = PeftModel.from_pretrained(base_llm, lora_dir)
            llm_test.eval()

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
                device,
                bridge,
            )

            args.test_output = old_out

        if not args.use_adaptive_dpo:
            load_and_test(best_loss_dir, "best_loss", "lora_best")

        dpo_lora_dir = os.path.join(args.save_dir, "dpo_final", "lora_dpo")
        if os.path.exists(dpo_lora_dir):
            print("\n[TEST-dpo_final] best_loss weights + dpo LoRA")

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
            llm_test = PeftModel.from_pretrained(base_llm, dpo_lora_dir)
            llm_test.eval()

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
                args.test_output = old_out.replace(".jsonl", "_dpo_final.jsonl")
            else:
                args.test_output = old_out + "_dpo_final"

            run_test_inference(args, test_loader, retriever, triple_proj, enhanced_prompt, llm_test, tok, device, bridge)
            args.test_output = old_out

    print(f"\n{'='*60}")
    print("[DONE]")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
