# -*- coding: utf-8 -*-
"""
Bridge from a pretrained Intent-Selector (S2WTM_Flex) to the Retriever.
(Gumbel-Top-k STE variant)

- theta() runs with gradients, so the encoder (encode/proj/tau) is trained end-to-end.
- select() uses Gumbel-Top-k with a straight-through estimator (STE):
    * forward : hard top-n selection (keeps I = n intent columns, multi-intent structure)
    * backward: gradients flow through the soft theta (encoder training)
    * Gumbel noise only while self.wae.training (exploration); eval is deterministic top-n
- The number of intents n is set by a cumulative threshold (cum_threshold, min_k, max_k).
- The decoder (beta) gradient path is unchanged.

NOTE:
  Only the n selected topics enter the forward graph, so the encoder learns to adjust
  theta of the *already selected* topics. Making the selection itself fully
  differentiable would require keeping all K columns or a soft mixture.
"""

from dataclasses import dataclass
import os
import torch
import torch.nn.functional as F

# ---------- helpers ----------
def _safe_load(path, device="cpu"):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)

def _load_G(g_cache, device, dtype=torch.bfloat16):
    obj = _safe_load(g_cache, device)
    if isinstance(obj, dict) and "G" in obj:
        G = obj["G"]
    else:
        G = obj
    return F.normalize(G.to(device=device, dtype=dtype), p=2, dim=1)

# ---------- bridge ----------
@dataclass
class SelectCfg:
    cum_threshold: float = 0.65
    min_k: int = 1
    max_k: int = 5
    normalize_rows: bool = True
    grad_to_beta: bool = False   # (no effect with the MLP decoder; kept for compatibility)
    tau_gumbel: float = 0.5      # Gumbel temperature (lower = more deterministic)
    select_mode: str = "topk_ste"   # "topk_ste"(A) | "gumbel_softmax"(B)
    #   A topk_ste       : Gumbel-Top-k + STE, gradients only to the selected topics' theta
    #   B gumbel_softmax : gumbel_softmax(hard) over n slots, gradients to all K (selection itself is differentiable)
    freeze_encoder: bool = False     # True: detach theta, no encoder gradients (decoder only)
    freeze_decoder: bool = False     # True: detach T, no decoder gradients (encoder only)
    use_gumbel: bool = True          # False: deterministic top-n also during training (STE kept)

class IntentSelectorBridge:
    def __init__(self, run_dir: str, g_cache: str, device: str = None,
                 select_cfg: SelectCfg = SelectCfg(), dtype=torch.bfloat16):

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.cfg = select_cfg
        self.dtype = dtype

        # --- load beta.npy (used only for analysis / drift) ---
        import numpy as np
        beta_np = np.load(os.path.join(run_dir, "beta.npy"))
        self._beta0 = torch.from_numpy(beta_np).to(self.device, dtype=self.dtype)  # (K,V)
        self.K, self.V = self._beta0.shape

        # --- load ckpt ---
        ck = _safe_load(os.path.join(run_dir, "ckpt.pt"), self.device)
        self.ckpt = ck
        self.dec_type = ck["config"].get("decoder_type", "mlp")

        # --- load G ---
        self.G = _load_G(g_cache, self.device, dtype=self.dtype)  # (V,D)
        self.D = self.G.size(1)
        assert self.G.size(0) == self.V, f"G vocab({self.G.size(0)}) != beta V({self.V})"

        # --- rebuild selector (WAE only) ---
        from src.model.Intent_selector.S2WTM_r import S2WTM_Flex
        self.selector = S2WTM_Flex(
            mode="emb", emb_dim=self.D, bow_dim=self.V,
            n_topic=self.K, decoder_type=self.dec_type,
            encode_dims=[self.D, 256, self.K],
            decode_dims=[self.K, 512, self.V],
            temperature=ck["config"].get("theta_temp", 0.8),
            proj_type="linear",
            dropout=0.0,
            batch_size=1,
            tau_w=ck["config"].get("tau_w", 1.3),
            basis_simplex=ck["config"].get("basis_simplex", False)
        ).to(self.device)

        self.selector.wae.load_state_dict(ck["net"], strict=False)
        self.selector.wae = self.selector.wae.to(dtype=self.dtype)
        self.selector.wae.eval()
        self.wae = self.selector.wae  # alias

        print(f"[IntentBridge/GumbelSTE] decoder_type={self.dec_type} | "
              f"encoder grad ENABLED | tau_gumbel={self.cfg.tau_gumbel}")

    # ---------- theta ----------
    # NOTE: no @torch.no_grad(); follows the ambient grad context.
    #   - in the training loop, select() builds a graph through the encoder (wae.requires_grad=True)
    #   - eval / inference call it under torch.no_grad(), so no graph is built
    def _theta_logits(self, q_emb: torch.Tensor) -> torch.Tensor:
        """Pre-softmax logits (1, K); differentiable through the encoder during training."""
        x = q_emb.to(self.device, dtype=self.dtype)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        z = self.wae.encode(x)
        z = F.normalize(z, p=2, dim=1)
        z = self.wae.proj(z)
        out = z / self.wae.tau()                       # (1,K)
        if self.cfg.freeze_encoder:
            out = out.detach()                         # block encoder gradients (decoder only)
        return out

    def theta(self, q_emb: torch.Tensor) -> torch.Tensor:
        return F.softmax(self._theta_logits(q_emb), dim=1)   # (1,K)

    # ---------- build intent embedding (decoder, grad O) ----------
    def _ensure_T(self) -> torch.Tensor:
        """Always build T from decoder output. Gradient flows to decoder MLP."""
        eye = torch.eye(self.K, device=self.device, dtype=self.dtype)

        if self.dec_type == "basis":
            logits = self.wae.topic_word_logits.to(self.dtype)
            beta = torch.softmax(logits / self.wae.tau_w, dim=1)
        else:  # mlp
            logits = self.wae.decode(eye).to(self.dtype)
            beta = torch.softmax(logits, dim=1)

        T = beta @ self.G
        T = F.normalize(T, p=2, dim=1) if self.cfg.normalize_rows else T
        if self.cfg.freeze_decoder:
            T = T.detach()                             # block decoder gradients (encoder only)
        return T

    # ---------- number of intents n (cumulative threshold) ----------
    @staticmethod
    def _pick_n(theta, thr, min_k, max_k):
        vals, _ = torch.sort(theta, dim=1, descending=True)
        csum = torch.cumsum(vals.float(), dim=1)
        n = int((csum[0] < float(thr)).sum().item()) + 1
        return max(min_k, min(max_k, n))

    # ---------- intent selection (Gumbel-Top-k + STE) ----------
    def select(self, q_emb: torch.Tensor, stochastic: bool = None):
        """
        returns: intent_embs(I=n, D, float32), sel_idx(n,), sel_vals(n,)
          - both modes: hard selection in the forward pass (n multi-intent columns)
          - select_mode="topk_ste"(A)       : gradients only to the selected topics' theta
          - select_mode="gumbel_softmax"(B) : gradients to all K (selection itself is differentiable)
        """
        logits = self._theta_logits(q_emb)             # (1,K) grad O
        theta = F.softmax(logits, dim=1)               # (1,K)
        K = theta.size(1)
        n = self._pick_n(theta, self.cfg.cum_threshold, self.cfg.min_k, self.cfg.max_k)
        n = min(n, K)

        if stochastic is None:
            stochastic = self.wae.training             # noise only during training
        stochastic = stochastic and self.cfg.use_gumbel  # always deterministic if use_gumbel=False

        T = self._ensure_T()                           # (K,D)

        # ============ (B) gumbel_softmax: differentiable selection (grad -> all K) ============
        if self.cfg.select_mode == "gumbel_softmax":
            tau = max(self.cfg.tau_gumbel, 1e-8)
            if stochastic:
                # n soft-one-hot slots (near one-hot forward, soft over all K backward)
                logits_n = logits.expand(n, -1)                       # (n,K)
                y = F.gumbel_softmax(logits_n.float(), tau=tau, hard=True, dim=1)  # (n,K)
            else:
                # deterministic: distinct top-n topics + STE (soft over all K)
                topk_idx = torch.topk(logits, n, dim=1).indices[0]    # (n,) distinct
                y_hard = F.one_hot(topk_idx, K).to(torch.float32)     # (n,K)
                y_soft = F.softmax(logits.float() / tau, dim=1).expand(n, -1)  # (n,K)
                y = y_hard + y_soft - y_soft.detach()
            intent_embs = (y @ T.float()).float()                    # (n,D)
            sel_idx = y.argmax(dim=1)
            sel_vals = theta[0, sel_idx]
            return intent_embs, sel_idx, sel_vals

        # ============ (A) topk_ste: grad -> selected topics' theta only ============
        theta_f = theta.float()
        if stochastic:
            u = torch.rand_like(theta_f).clamp_min(1e-8)
            g = -torch.log(-torch.log(u))
            scores = (torch.log(theta_f.clamp_min(1e-8)) + g) / max(self.cfg.tau_gumbel, 1e-8)
        else:
            scores = theta_f
        topk_idx = torch.topk(scores, n, dim=1).indices[0]           # (n,)

        hard = torch.zeros_like(theta)
        hard[0, topk_idx] = 1.0
        w = hard + theta - theta.detach()              # (1,K) STE: fwd=1, bwd=θ
        sel_w = w[0, topk_idx].unsqueeze(-1)           # (n,1)
        intent_embs = (T.index_select(0, topk_idx) * sel_w).float()  # (n,D)

        sel_vals = theta[0, topk_idx]
        return intent_embs, topk_idx, sel_vals

    # ---------- optional: beta drift regularization ----------
    def get_beta_drift_loss(self, alpha: float = 0.1) -> torch.Tensor:
        if self._beta0 is None:
            return torch.tensor(0.0, device=self.device, dtype=self.dtype)

        eye = torch.eye(self.K, device=self.device, dtype=self.dtype)
        if self.dec_type == "basis":
            logits = self.wae.topic_word_logits.to(self.dtype)
            beta_cur = torch.softmax(logits / self.wae.tau_w, dim=1)
        else:
            logits = self.wae.decode(eye).to(self.dtype)
            beta_cur = torch.softmax(logits, dim=1)

        beta0 = self._beta0.clamp_min(1e-8)
        beta_cur = beta_cur.clamp_min(1e-8)
        kl = (beta0 * (beta0.log() - beta_cur.log())).sum()
        return (alpha * kl).to(self.dtype)
