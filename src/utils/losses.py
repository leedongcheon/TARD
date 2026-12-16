"""
Loss / mask utilities for the joint + ADPO pipeline.
Pure torch functions factored out of train_joint.py.
"""
import torch
import torch.nn.functional as F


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
    scores_IT,  # shape (I, T)
    k=100,
    temperature=0.1,
    positive_mask_T=None,  # shape (T,)
    cap=None,
    eps=1e-6,
):
    """
    Intent diversity loss:
    - scores_IT: (I, T) where each row is an intent over triples
    - Goal: make the selection distributions of different intents less correlated (i.e. more diverse)
    """
    if scores_IT.dim() != 2:
        raise ValueError(f"scores_IT must be 2D (I,T), got {scores_IT.shape}")

    I, T = scores_IT.shape
    if I <= 1 or T == 0:
        return scores_IT.sum() * 0.0

    k = min(int(k), int(T))
    # per-intent top-k
    topk_indices = torch.topk(scores_IT, k, dim=-1).indices  # (I,k)
    union_indices = torch.unique(topk_indices.reshape(-1))   # (U,)

    # apply cap
    if cap is not None and union_indices.numel() > cap:
        max_scores = scores_IT[:, union_indices].max(dim=0)[0]  # (U,)
        top_cap = torch.topk(max_scores, k=int(cap), largest=True).indices
        union_indices = union_indices[top_cap]

    scores_subset = scores_IT[:, union_indices]  # (I,U)

    # positive mask (optionally exclude gold triples from the diversity term)
    if positive_mask_T is not None:
        pos_subset = positive_mask_T[union_indices]  # (U,)
        scores_subset = scores_subset.clone()
        scores_subset[:, pos_subset] = -100.0

    # per-intent distribution via temperature softmax
    P = F.softmax(scores_subset / max(float(temperature), eps), dim=-1)  # (I,U)

    # numerical stability for corrcoef: avoid zero variance
    P = P - P.mean(dim=1, keepdim=True)
    P = P / (P.std(dim=1, keepdim=True) + eps)

    C = (P @ P.t()) / (P.size(1) + eps)  # (I,I)
    mask = ~torch.eye(I, dtype=torch.bool, device=C.device)
    return C[mask].abs().mean()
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
        # default behaviour
        mask = 1.0 + beta * (s / I_den)

    elif mode == "consensus":
        # emphasize only when selected by 2+ intents
        mask = 1.0 + beta * torch.relu(s - 1.0) / I_den

    else:
        raise ValueError(f"Unknown emphasis_mode: {mode}")

    if dtype is not None:
        mask = mask.to(dtype=dtype)
    if device is not None:
        mask = mask.to(device=device)

    return mask


def compute_retriever_losses(args, logits_TI, target_triple_probs):
    """
    Retriever loss shared by train / val (identical except for noise)
    ret_loss = focal + rank
    div_loss = decorr + pattern(optional)
    """
    target = target_triple_probs.to(device=logits_TI.device, dtype=logits_TI.dtype)

    bce = focal_loss_with_pos_weight(logits_TI, target, alpha=0.75, gamma=1.0)
    rank_loss = ranking_loss_vectorized(logits_TI, target, margin=2.0)
    decorr = 0
    if args.use_pattern_div:
        scores_IT = logits_TI.transpose(0, 1)

        pos_mask_T = (target > 0.5) if args.pattern_use_pos_mask else None  # (T,)
        p_loss = pattern_diversity_loss_intent(
            scores_IT,
            k=args.pattern_k,
            temperature=args.pattern_temp,
            positive_mask_T=pos_mask_T,
            cap=args.pattern_cap
        )
    else:
        # zero with matching device / dtype
        p_loss = logits_TI.sum() * 0.0

    ret_loss = bce + args.rank_weight * rank_loss
    div_loss = args.diversity_weight * decorr + args.pattern_div_weight * p_loss
    return ret_loss, div_loss
