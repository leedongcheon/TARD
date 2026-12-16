"""Adaptive DPO (ADPO) subsystem — ported from Adaptive_DPO_final.py."""
import torch
import torch.nn.functional as F
import os
import json
import re
import string
from torch import amp
from torch.optim import AdamW
from tqdm import tqdm
from pathlib import Path
from src.setup import prepare_sample
from src.utils.losses import compute_emphasis_mask
from src.selection import per_intent_topk_no_noise, get_per_intent_quota
from src.prompt import (create_fact_texts_with_markers_v2, create_fact_texts_without_markers,
                        get_system_prompt)


def resolve_best_loss_dir(path: str) -> str:
    """
    Accepts either
      - .../best_loss  (checkpoint files directly inside)
      - .../run_dir    (checkpoint files under best_loss/)
    and returns the actual checkpoint directory.
    """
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
    # scoring.py: normalize(s2) in normalize(s1)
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


def f1_any_score_scoring(prediction_text: str, gold_list: list[str], question: str) -> float:
    """
    F1 in [0, 1], computed as in scoring.py's f1_any_style.
    - prediction_text: the full generated text
    - gold_list: list of gold answer entities
    - question: used by the double_check rules
    """
    prediction_text = _to_text_scoring(prediction_text)
    answer = sorted(_remove_duplicates(gold_list or []), key=len, reverse=True)
    double_check = _double_check_from_question(question)

    # scoring.py: pred_list is usually the string split by "\n"
    pred_list = prediction_text.split("\n") if isinstance(prediction_text, str) else prediction_text

    # reuse the f1_any_style logic from scoring.py (defined below)
    f1, p, r = f1_any_style_scoring(pred_list, answer, double_check)
    return float(f1)


def f1_any_style_scoring(prediction_list, answer, double_check):
    """
    Same implementation as f1_any_style in scoring.py.
    """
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


def get_llm_embed_device(llm):
    return llm.get_input_embeddings().weight.device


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


def greedy_generate_from_prefix(llm, tokenizer, prefix_embeds, max_new_tokens):
    import torch

    device = prefix_embeds.device
    was_training = llm.training
    orig_use_cache = getattr(llm.config, "use_cache", False)

    try:
        llm.eval()
        llm.config.use_cache = True

        attn = torch.ones(prefix_embeds.size()[:-1], dtype=torch.long, device=device)

        # return_dict_in_generate=False keeps it light (sequences only)
        seqs = llm.generate(
            inputs_embeds=prefix_embeds,
            attention_mask=attn,
            max_new_tokens=int(max_new_tokens),
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            return_dict_in_generate=False,
        )

        # seqs: (B, L)
        seq = seqs[0]

        text = tokenizer.decode(seq, skip_special_tokens=True)

        # if the prompt is echoed, keep only the text after 'Answer:'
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

    # important: no KV cache when computing losses / log-probs (avoids OOM)
    out = llm(inputs_embeds=full, attention_mask=attn, use_cache=False)
    logits = out.logits  # (1, L, V)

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


def build_plain_weighted_prefixes(
    args, sample, retriever, triple_proj, enhanced_prompt, llm_policy, llm_ref, tokenizer, device, bridge
):
    """
    Returns:
      prefix_w_policy, prefix_p_policy, prefix_w_ref, prefix_p_ref
      gold_list, gold_text
      debug dict (facts, selected_s_sum, etc.)
    """
    sys_prompt_text = get_system_prompt()
    llm_dtype = next(llm_policy.parameters()).dtype

    # static embeds per LLM (device_map safe)
    emb_pol, kg_start_pol, kg_end_pol, ans_lead_pol = precompute_static_embeds_for_llm(llm_policy, tokenizer)
    emb_ref, kg_start_ref, kg_end_ref, ans_lead_ref = precompute_static_embeds_for_llm(llm_ref, tokenizer)

    # ---- prepare sample tensors ----
    (h_id_tensor, r_id_tensor, t_id_tensor, q_emb,
     entity_embs, num_non_text_entities, relation_embs, topic_entity_one_hot,
     target_triple_probs, _) = prepare_sample(device, sample)

    q_emb = q_emb.to(device=device)
    entity_embs = entity_embs.to(device=device)
    relation_embs = relation_embs.to(device=device)
    if torch.is_floating_point(topic_entity_one_hot):
        topic_entity_one_hot = topic_entity_one_hot.to(device=device)

    # intent selection (frozen)
    intent_embs, _, _ = bridge.select(q_emb)
    if intent_embs is not None:
        intent_embs = intent_embs.to(device=device)

    # retriever forward (no grad)
    logits_TI, entity_features = retriever(
        h_id_tensor, r_id_tensor, t_id_tensor, q_emb,
        entity_embs, num_non_text_entities,
        relation_embs, topic_entity_one_hot,
        external_intents=intent_embs,
        return_entity_features=True
    )

    T, I = logits_TI.shape
    k_each = get_per_intent_quota(I, args.per_intent_total)

    # DPO stage: deterministic selection
    intent_masks = per_intent_topk_no_noise(logits_TI, k_each).to(dtype=logits_TI.dtype)
    s_sum = intent_masks.sum(dim=1)

    # triple embeds (projector frozen)
    h_embs = entity_features[h_id_tensor]
    r_embs = relation_embs[r_id_tensor]
    t_embs = entity_features[t_id_tensor]
    triple_inputs = torch.cat([h_embs, r_embs, t_embs], dim=1)
    triple_embeds = triple_proj(triple_inputs) 
    triple_embeds = triple_embeds.to(dtype=llm_dtype)
    triple_embeds = F.normalize(triple_embeds, p=2, dim=1)

    # weighted structural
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
    # ===== Selection: consensus + fixed_total_test align (same as do_test) =====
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

    # fallback (if still 0)
    if sel_indices.numel() == 0:
        sel_indices = torch.topk(mask, k=1).indices

    selected_s_sum = s_sum[sel_indices]
    selected_mask_w = mask[sel_indices]
    selected_struct_w = weighted_structural[sel_indices]
    selected_struct_p = triple_embeds[sel_indices]
    selected_mask_p = torch.ones_like(selected_mask_w)

    # different fact texts for weighted (W) and plain (P)
    entity_list = sample["text_entity_list"] + sample["non_text_entity_list"]

    # W: WITH consensus markers (High confidence, Medium confidence, etc.)
    facts_w, is_header_w, mapping_w = create_fact_texts_with_markers_v2(
        entity_list, sample, sel_indices, selected_s_sum
    )


    # P: WITHOUT markers (plain triples only)
    facts_p = create_fact_texts_without_markers(entity_list, sample, sel_indices)
    is_header_p = [False] * len(facts_p)
    mapping_p = list(range(len(facts_p)))

    # prompts per LLM - POLICY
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

    # prompts per LLM - REFERENCE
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

    # important: no KV cache in the training forward pass either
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
    """
    Design goals:
      1) never apply DPO (weighted > plain) on samples where plain is better, which would teach the wrong preference
      2) reduce noisy log-prob-only updates on ties; apply only weak SFT when needed
      3) use the reference model only as an anchor in the DPO loss to limit policy drift

    Update rule:
      - weighted better (score_w >= score_p - margin): DPO(weighted > plain) + sft_w * SFT(weighted)
      - plain better (score_p > score_w + margin): no DPO; only weak SFT on weighted
      - tie (|diff| <= tau_f1): optionally skip if logp_diff is also small, otherwise very weak SFT on weighted
    """

    import os, json
    from pathlib import Path
    import torch
    from torch import amp
    from torch.optim import AdamW
    from tqdm import tqdm

    print("\n" + "=" * 80)
    print("🚀 Starting Adaptive DPO Stage (SAFE: avoid inverse learning)")
    print("=" * 80)

    # ---- freeze non-LLM ----
    for name, module in [
        ("Retriever", retriever),
        ("Triple Projector", triple_proj),
        ("Enhanced Prompt", enhanced_prompt),
        ("Intent Selector", bridge.selector.wae),
    ]:
        module.eval()
        for p in module.parameters():
            p.requires_grad = False
        print(f"  ✓ {name}: Frozen")

    policy_llm.train()
    policy_llm.config.use_cache = False

    ref_llm.eval()
    ref_llm.config.use_cache = False
    for p in ref_llm.parameters():
        p.requires_grad = False

    # ---- logging ----
    dpo_stats_path = os.path.join(args.save_dir, "adpo_stats.jsonl")
    dpo_debug_path = os.path.join(args.save_dir, "adpo_debug_cases.jsonl")
    for path in [dpo_stats_path, dpo_debug_path]:
        if os.path.exists(path):
            os.remove(path)

    print(f"\n[Logging]\n  Stats: {dpo_stats_path}\n  Debug: {dpo_debug_path}")

    # ---- optimizer ----
    opt = AdamW(
        [{"params": [p for p in policy_llm.parameters() if p.requires_grad], "lr": args.lr_llm}],
        weight_decay=0.001,
    )
    gas = max(1, int(getattr(args, "gradient_accumulation_steps", 1)))

    # ---- hyperparams ----
    beta = float(getattr(args, "dpo_beta", 0.1))
    sft_w = float(getattr(args, "dpo_sft_weight", 1.0))

    skip_ties = bool(getattr(args, "dpo_skip_ties", True))
    tau_f1 = float(getattr(args, "dpo_tau_f1", 0.02))
    tau_logp = float(getattr(args, "dpo_tau_logp", 2.0))

    max_steps = int(getattr(args, "dpo_max_steps", 0))
    debug_left = int(getattr(args, "dpo_debug_n", 10))

    # options (read with getattr, so they work without parser entries)
    margin = float(getattr(args, "dpo_margin", 0.02))                 # recommended 0.00-0.02
    plain_sft_scale = float(getattr(args, "dpo_plain_sft_scale", 0.5)) # weighted-SFT scale when plain is better
    tie_sft_scale = float(getattr(args, "dpo_tie_sft_scale", 0.1))     # weighted-SFT scale on non-skipped ties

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
        print(f"📊 DPO Epoch {ep + 1}/{args.dpo_epochs}")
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

            "avg_logp_diff_sum": 0.0,   # computed on ties only; accumulates 0 when there is no value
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

            # ---- build prefixes ----
            with torch.no_grad():
                pw_pol, pp_pol, pw_ref, pp_ref, gold_list, gold_text, debug_info = build_plain_weighted_prefixes(
                    args, sample, retriever, triple_proj, enhanced_prompt,
                    policy_llm, ref_llm, tokenizer, device, bridge
                )

            # ---- generate + score ----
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

            # ---- tie handling (optional logp) ----
            logp_diff = None
            if abs(score_diff) <= tau_f1:
                if skip_ties:
                    # on ties, compute logp_diff with the policy and skip if it is <= tau_logp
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

                # non-skipped tie: no DPO, weak SFT on weighted only
                dpo_loss = (pw_pol.sum() * 0.0)  # device-safe zero
                sft_loss = compute_sft_loss(policy_llm, tokenizer, pw_pol, gold_text, args.dpo_sft_max_len)
                total_loss = tie_sft_scale * sft_loss
                decision = "tie_sft"

            # ---- plain better: no DPO (avoid learning the wrong preference), weighted SFT only ----
            elif score_diff < -margin:
                dpo_loss = (pw_pol.sum() * 0.0)
                sft_loss = compute_sft_loss(policy_llm, tokenizer, pw_pol, gold_text, args.dpo_sft_max_len)
                total_loss = plain_sft_scale * sft_loss
                decision = "plain_better_sft"

            # ---- weighted better or within margin: DPO + SFT ----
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
        print(f"📈 Epoch {ep + 1} Summary (SAFE Adaptive DPO)")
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
    print("💾 Saved DPO Model (SAFE)")
    print("=" * 80)
    print(f"LoRA weights: {lora_path}")
    print(f"Stats log: {dpo_stats_path}")
    print(f"Debug log: {dpo_debug_path}")
    print("=" * 80 + "\n")
