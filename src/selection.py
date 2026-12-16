"""Intent/triple selection utilities (per-intent top-k, Gumbel-STE mask)."""
import torch
import torch.nn.functional as F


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


def bernoulli_gumbel_softmax_selectprob(logits_TI, t=1.0, eps=1e-8):
    """
    logits_TI: [T, I]
    return:
      y_soft: [T, I]  (select prob per triple per intent)
    """
    # p = sigmoid(logits)
    p = torch.sigmoid(logits_TI).clamp(eps, 1 - eps)     # [T,I]
    log_p = torch.log(p)
    log_1mp = torch.log1p(-p)

    # 2-class logits: [T,I,2]  (select / not-select)
    two_class = torch.stack([log_p, log_1mp], dim=-1)

    # Gumbel noise: [T,I,2]
    u = torch.rand_like(two_class).clamp(eps, 1 - eps)
    g = -torch.log(-torch.log(u))

    z_soft = F.softmax((two_class + g) / float(t), dim=-1)   # [T,I,2]
    y_soft = z_soft[..., 0]                                  # [T,I] (select prob)
    return y_soft


def bernoulli_topk_ste_mask(logits_TI, k, t=1.0):
    """
    Drop-in replacement for your gumbel_topk_batch.

    logits_TI: [T, I]
    k: int (per-intent top-k over T)
    return:
      mask_TI: [T, I]  (STE mask)
    """
    if logits_TI.dim() == 1:
        logits_TI = logits_TI.unsqueeze(1)

    T, I = logits_TI.shape
    k_eff = min(int(k), int(T))
    if k_eff <= 0:
        return torch.zeros_like(logits_TI)

    # 1) soft probs (Bernoulli relaxed)
    y_soft = bernoulli_gumbel_softmax_selectprob(logits_TI, t=t)  # [T,I]

    # 2) hard top-k per intent (over T)
    topk_idx = torch.topk(y_soft, k_eff, dim=0, largest=True, sorted=False).indices  # [k,I]

    y_hard = torch.zeros_like(y_soft)  # [T,I]
    y_hard.scatter_(0, topk_idx, 1.0)

    # 3) STE
    y_ste = y_hard + y_soft - y_soft.detach()
    return y_ste
