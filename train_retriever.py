import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config.retriever import load_yaml
from src.dataset.retriever import RetrieverDataset, collate_joint_retriever_llm
from src.model.intent_aware_retriever import MultiIntentRetriever
from src.model.intent_selector import IntentSelectorBridge, SelectCfg
from src.setup import set_seed, prepare_sample

from src.settings import DATASETS, INTENT_SELECTION, RETRIEVER_PRETRAIN, get_paths

def focal_loss_with_pos_weight(logits, targets, alpha=0.75, gamma=2.0):
    logits = logits.float()
    targets = targets.float()
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    pt = torch.exp(-bce)
    alpha_t = torch.where(targets == 1.0, alpha, 1.0 - alpha)
    loss = alpha_t * (1 - pt) ** gamma * bce
    return loss.mean()


def ranking_loss_vectorized(logits_TI, targets_T, margin=2.0):
    scores = logits_TI.float().mean(dim=1)
    pos = scores[targets_T > 0.5]
    neg = scores[targets_T <= 0.5]
    if pos.numel() == 0 or neg.numel() == 0:
        return scores.sum() * 0.0
    diff = pos.unsqueeze(1) - neg.unsqueeze(0)
    return F.relu(margin - diff).mean()


def pattern_diversity_loss(
    logits_TI,
    k=100,
    temperature=0.1,
    positive_mask=None,
    eps=1e-6,
):
    scores_IT = logits_TI.transpose(0, 1)
    I, T = scores_IT.shape
    if I <= 1 or T == 0:
        return scores_IT.sum() * 0.0

    k = min(int(k), int(T))
    topk_idx = torch.topk(scores_IT, k, dim=-1).indices
    union_idx = torch.unique(topk_idx.reshape(-1))

    if positive_mask is not None:
        pm = positive_mask[union_idx]
        if pm.any():
            scores_IT = scores_IT.clone()
            scores_IT[:, union_idx[pm]] = -100.0

    scores_sub = scores_IT[:, union_idx]
    P = F.softmax(scores_sub / max(float(temperature), eps), dim=-1)
    P = P - P.mean(dim=1, keepdim=True)
    P = P / (P.std(dim=1, keepdim=True) + eps)

    C = (P @ P.t()) / (P.size(1) + eps)
    mask = ~torch.eye(I, dtype=torch.bool, device=C.device)
    return C[mask].abs().mean()


@torch.no_grad()
def eval_epoch(device, loader, model, bridge):
    model.eval()
    bridge.selector.wae.eval()

    recalls = []
    for sample in loader:
        (
            h_id, r_id, t_id, q_emb, entity_embs,
            num_non_text_entities, relation_embs,
            topic_entity_one_hot, target_triple_probs, _
        ) = prepare_sample(device, sample)

        intent_embs, _, _ = bridge.select(q_emb)
        logits = model(
            h_id, r_id, t_id, q_emb,
            entity_embs, num_non_text_entities,
            relation_embs, topic_entity_one_hot,
            external_intents=intent_embs
        )

        avg_scores = logits.mean(dim=-1)
        target_ids = torch.where(target_triple_probs > 0.5)[0]
        if target_ids.numel() == 0:
            continue

        ranks = torch.argsort(avg_scores, descending=True)
        inv = torch.empty_like(ranks)
        inv[ranks] = torch.arange(len(ranks), device=ranks.device)

        recall = (inv[target_ids] < 100).float().mean().item()
        recalls.append(recall)

    return float(np.mean(recalls)) if recalls else 0.0


def train_epoch(device, loader, model, bridge, optimizer, args, epoch):
    model.train()

    retriever_dtype = torch.float32
    total_loss = 0.0
    pattern_loss_sum = 0.0

    c2_ratios = []

    for step, sample in enumerate(tqdm(loader, desc=f"Epoch {epoch}", leave=False)):
        (
            h_id, r_id, t_id, q_emb, entity_embs,
            num_non_text_entities, relation_embs,
            topic_entity_one_hot, target_triple_probs, _
        ) = prepare_sample(device, sample)

        q_emb = q_emb.to(dtype=retriever_dtype)
        entity_embs = entity_embs.to(dtype=retriever_dtype)
        relation_embs = relation_embs.to(dtype=retriever_dtype)
        if torch.is_floating_point(topic_entity_one_hot):
            topic_entity_one_hot = topic_entity_one_hot.to(dtype=retriever_dtype)

        intent_embs, _, _ = bridge.select(q_emb)
        logits = model(
            h_id, r_id, t_id, q_emb,
            entity_embs, num_non_text_entities,
            relation_embs, topic_entity_one_hot,
            external_intents=intent_embs
        )

        T, I = logits.shape
        target_triple_probs = target_triple_probs.to(device)
        target_exp = target_triple_probs.unsqueeze(-1).expand(-1, I)

        bce = focal_loss_with_pos_weight(logits, target_exp)
        rank = ranking_loss_vectorized(logits, target_triple_probs)
        task_loss = bce + 0.1 * rank

        positive_mask = (target_triple_probs > 0.5)
        pat_loss = pattern_diversity_loss(
            logits,
            k=args.pattern_k,
            temperature=args.pattern_temp,
            positive_mask=positive_mask
        )

        loss = task_loss + args.pattern_div_weight * pat_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(model.parameters()) + list(bridge.selector.wae.parameters()),
            0.5
        )
        optimizer.step()

        total_loss += loss.item()
        pattern_loss_sum += pat_loss.item()

        with torch.no_grad():
            k_each = min(args.consensus_log_k_each, T)
            mask = torch.zeros_like(logits)
            _, idx = torch.topk(logits, k_each, dim=0)
            mask.scatter_(0, idx, 1.0)
            s_sum = mask.sum(dim=1)
            c2_ratios.append((s_sum >= 2).float().mean().item())

    n = max(1, len(loader))
    return {
        "loss": total_loss / n,
        "pattern": pattern_loss_sum / n,
        "ratio_c2": float(np.mean(c2_ratios)) if c2_ratios else 0.0
    }


def main(args):
    NUM_INTENTS = 3
    SELECTOR_LR = 5e-6

    config = load_yaml(f"configs/retriever/{args.dataset}.yaml")
    device = torch.device("cuda:0")
    set_seed(config["env"]["seed"])
    run_dir = get_paths(args.dataset)["retriever"]
    os.makedirs(run_dir, exist_ok=True)
    train_set = RetrieverDataset(config=config, split="train")
    val_set = RetrieverDataset(config=config, split="val")

    train_loader = DataLoader(
        train_set, batch_size=1, shuffle=True,
        collate_fn=collate_joint_retriever_llm
    )
    val_loader = DataLoader(
        val_set, batch_size=1,
        collate_fn=collate_joint_retriever_llm
    )

    emb_size = train_set[0]["q_emb"].shape[-1]

    model = MultiIntentRetriever(
        emb_size=emb_size,
        topic_pe=config["retriever"]["topic_pe"],
        DDE_kwargs=config["retriever"]["DDE_kwargs"],
        num_intents=NUM_INTENTS
    ).to(device)

    bridge = IntentSelectorBridge(
        run_dir=args.intent_run_dir,
        g_cache=args.g_cache,
        device=device,
        select_cfg=SelectCfg(
            cum_threshold=args.cum_threshold,
            min_k=args.min_k,
            max_k=args.max_k,
            grad_to_beta=args.grad_to_beta
        )
    )

    optimizer = Adam(
        [
            {"params": model.parameters(), "lr": config["optimizer"]["lr"]},
        ],
        weight_decay=config["optimizer"].get("weight_decay", 0.0)
    )

    best_recall = 0.0
    for epoch in range(1, config["train"]["num_epochs"] + 1):
        train_log = train_epoch(device, train_loader, model, bridge, optimizer, args, epoch)
        val_recall = eval_epoch(device, val_loader, model, bridge)

        print(
            f"[Epoch {epoch}] "
            f"Loss={train_log['loss']:.4f} "
            f"Pattern={train_log['pattern']:.4f} "
            f"c_t>=2={train_log['ratio_c2']:.4f} | "
            f"Recall@100={val_recall:.4f}"
        )

        if val_recall > best_recall:
            best_recall = val_recall
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "selector_state_dict": bridge.selector.wae.state_dict(),
                    "best_recall": best_recall,
                    "epoch": epoch,
                    "config": config,
                    "args": vars(args),
                },
                os.path.join(run_dir, "best.pth")
            )

    print(f"[DONE] Best Recall@100 = {best_recall:.4f}")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("-d", "--dataset", required=True, choices=DATASETS)
    args = p.parse_args()

    paths = get_paths(args.dataset)
    args.intent_run_dir = paths["intent_selector"]
    args.g_cache = paths["g_cache"]
    vars(args).update(INTENT_SELECTION[args.dataset])
    vars(args).update(RETRIEVER_PRETRAIN)
    main(args)
