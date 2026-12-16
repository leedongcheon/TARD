"""Inference / test-time generation (prompt build + generate + metrics)."""
import torch
import torch.nn.functional as F
import os
import json
import numpy as np
from tqdm import tqdm
from src.metrics import extract_ans_lines, compute_hit_score
from src.prompt import get_system_prompt, create_fact_texts_with_markers_v2
from src.selection import per_intent_topk_no_noise, get_per_intent_quota
from src.utils.losses import compute_emphasis_mask
from src.setup import prepare_sample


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
    split="val",              # "val" or "test" (used for logging)
    max_samples=None,         # subset for val, all samples for test
    fixed_total=None,         # e.g. 100; if None, only triples with consensus > 0 are used
    save_predictions=False,   # whether to write predictions to jsonl
    save_path=None,           # output path
):

    # ===== mode & dtype =====
    retriever.eval()
    triple_proj.eval()
    enhanced_prompt_module.eval()
    llm.eval()
    llm_dtype = next(llm.parameters()).dtype

    # keep dtype; only move to the right device if needed
    retriever.to(device)
    triple_proj.to(device)
    enhanced_prompt_module.to(device)
    if hasattr(llm, "config"):
        prev_cache = getattr(llm.config, 'use_cache', False)
        llm.config.use_cache = True
    else:
        prev_cache = None

    sys_prompt_text = get_system_prompt()

    # answer lead tokens (shared by test / val)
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

    # max_samples for val
    if max_samples is None:
        total_iter = len(dataloader)
    else:
        total_iter = min(max_samples, len(dataloader))

    for idx, sample in enumerate(tqdm(dataloader, desc=f"{split}-inference")):
        if idx >= total_iter:
            break

        # ===== prepare sample =====
        (h_id_tensor, r_id_tensor, t_id_tensor, q_emb,
         entity_embs, num_non_text_entities,
         relation_embs, topic_entity_one_hot,
         target_triple_probs, _) = prepare_sample(device, sample)

        q_emb = q_emb.to(device=device)
        entity_embs = entity_embs.to(device=device)
        relation_embs = relation_embs.to(device=device)
        if torch.is_floating_point(topic_entity_one_hot):
            topic_entity_one_hot = topic_entity_one_hot.to(device=device)

        # ===== Intent embedding =====
        intent_embs, _, _ = bridge.select(q_emb)
        if intent_embs is not None:
            intent_embs = intent_embs.to(device=device)
        # ===== Retriever forward =====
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

        # deterministic per-intent top-k
        intent_masks = per_intent_topk_no_noise(logits_TI, k_each).to(dtype=logits_TI.dtype)
        s_sum = intent_masks.sum(dim=1)  # [T]

        # ===== Triple projection + normalization =====
        h_embs = entity_features[h_id_tensor]
        r_embs = relation_embs[r_id_tensor]
        t_embs = entity_features[t_id_tensor]

        triple_inputs = torch.cat([h_embs, r_embs, t_embs], dim=1)
        triple_embeds = triple_proj(triple_inputs)  # computed in float32
        triple_embeds = triple_embeds.to(dtype=llm_dtype)  # cast only the output to bfloat16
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
            bias_input = s_sum.unsqueeze(-1)  # [T,1]
            bias_vecs = enhanced_prompt_module.overlap_encoder(bias_input)
            bias_vecs = F.normalize(bias_vecs, p=2, dim=1)
            bias_vecs = bias_vecs.to(dtype=llm_dtype)
            weighted_structural = weighted_structural + bias_vecs

        # ===== Selection: consensus + optional fixed_total =====
        sel_mask = s_sum > 0
        sel_indices = torch.nonzero(sel_mask, as_tuple=True)[0]  # [K]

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

        # fallback: if nothing is selected, mask the top-1
        if sel_indices.numel() == 0:
            sel_indices = torch.topk(mask, k=1).indices

        selected_structural = weighted_structural[sel_indices]
        selected_mask_values = mask[sel_indices]
        selected_s_sum = s_sum[sel_indices]

        # ===== Structured facts + neural prompt =====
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

        # ===== LLM generation =====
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

        # ===== Metrics =====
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

    # ===== save (e.g. for test) =====
    if save_predictions and save_path is not None:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[{split.upper()}] saved {len(results)} predictions to {save_path}")

    # restore use_cache
    if prev_cache is not None and hasattr(llm, "config"):
        llm.config.use_cache = prev_cache

    return results, summary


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
        max_samples=None,                 # all test samples
        fixed_total=fixed_total,
        save_predictions=True,
        save_path=args.test_output,
    )

    print(f"[TEST] hit_rate={summary['hit_rate']:.4f} | "
          f"gold_recall={summary['avg_gold_recall']:.4f} | "
          f"num_samples={summary['num_samples']}")
