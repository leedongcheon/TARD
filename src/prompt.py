"""Shared prompt / fact-text / selection helpers (shared by joint training and ADPO)."""
import torch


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

    # ===============================
    # 1) Consensus-based groups (cnt >= 2)
    # ===============================
    for cnt in sorted([c for c in groups if c >= 2], reverse=True):

        # number of stars = consensus count
        stars = "*" * cnt

        # the meaning of the stars is verbalized by category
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

    # ===============================
    # 2) Single-intent facts (cnt == 1)
    # ===============================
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
