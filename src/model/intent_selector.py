from dataclasses import dataclass
import os
import torch
import torch.nn.functional as F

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

@dataclass
class SelectCfg:
    cum_threshold: float = 0.65
    min_k: int = 1
    max_k: int = 5
    normalize_rows: bool = True
    grad_to_beta: bool = False

class IntentSelectorBridge:
    def __init__(self, run_dir: str, g_cache: str, device: str = None,
                 select_cfg: SelectCfg = SelectCfg(), dtype=torch.bfloat16):

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.cfg = select_cfg
        self.dtype = dtype

        import numpy as np
        beta_np = np.load(os.path.join(run_dir, "beta.npy"))
        self._beta0 = torch.from_numpy(beta_np).to(self.device, dtype=self.dtype)
        self.K, self.V = self._beta0.shape

        ck = _safe_load(os.path.join(run_dir, "ckpt.pt"), self.device)
        self.ckpt = ck
        self.dec_type = ck["config"].get("decoder_type", "mlp")

        self.G = _load_G(g_cache, self.device, dtype=self.dtype)
        self.D = self.G.size(1)
        assert self.G.size(0) == self.V, f"G vocab({self.G.size(0)}) != beta V({self.V})"

        from src.model.topic_model.s2wtm import S2WTM_Flex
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
        self.wae = self.selector.wae

        print(f"[IntentBridge] decoder_type={self.dec_type} | beta from decoder (dynamic)")

    @torch.no_grad()
    def theta(self, q_emb: torch.Tensor) -> torch.Tensor:
        x = q_emb.to(self.device, dtype=self.dtype)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        z = self.wae.encode(x)
        z = F.normalize(z, p=2, dim=1)
        z = self.wae.proj(z)
        return F.softmax(z / self.wae.tau(), dim=1)

    def _ensure_T(self) -> torch.Tensor:
        eye = torch.eye(self.K, device=self.device, dtype=self.dtype)

        if self.dec_type == "basis":
            logits = self.wae.topic_word_logits.to(self.dtype)
            beta = torch.softmax(logits / self.wae.tau_w, dim=1)
        else:
            logits = self.wae.decode(eye).to(self.dtype)
            beta = torch.softmax(logits, dim=1)

        T = beta @ self.G
        return F.normalize(T, p=2, dim=1) if self.cfg.normalize_rows else T

    @staticmethod
    def _pick(theta, thr, min_k, max_k):
        vals, idx = torch.sort(theta, dim=1, descending=True)
        csum = torch.cumsum(vals, dim=1)
        n = int((csum[0] < float(thr)).sum().item()) + 1
        n = max(min_k, min(max_k, n))
        return idx[0, :n].contiguous(), vals[0, :n].contiguous()

    def select(self, q_emb: torch.Tensor):
        theta = self.theta(q_emb)
        sel_idx, sel_vals = self._pick(
            theta,
            self.cfg.cum_threshold,
            self.cfg.min_k,
            self.cfg.max_k,
        )
        T = self._ensure_T()
        intent_embs = T.index_select(0, sel_idx)

        intent_embs = intent_embs.float()

        return intent_embs, sel_idx, sel_vals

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
