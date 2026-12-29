import os, csv, math, json, pickle, argparse, random, multiprocessing as mp, hashlib
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

from src.model.topic_model.topic_datasets import build_unified_topic_datasets
from src.model.topic_model.s2wtm import S2WTM_Flex
from src.settings import DATASETS, SEED, get_paths


def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def _as_str(x): return str(x) if not isinstance(x, str) else x

def safe_torch_load(path, map_location="cpu", prefer_weights_only=True):
    try:
        if prefer_weights_only:
            return torch.load(path, map_location=map_location, weights_only=True)
        return torch.load(path, map_location=map_location)
    except TypeError:
        return torch.load(path, map_location=map_location)

def _load_any(p):
    try:
        return safe_torch_load(p, map_location="cpu", prefer_weights_only=False)
    except Exception:
        with open(p, "rb") as f:
            return pickle.load(f)

def load_id2q_from_pkl(pkl_path: str) -> Dict[str, str]:
    data = _load_any(pkl_path)
    out = {}
    def push(k, v):
        if k is None or v is None: return
        k = _as_str(k)
        if k not in out: out[k] = v
    if isinstance(data, dict):
        src = data.get("data", data)
        if isinstance(src, dict):
            for k, d in src.items():
                if isinstance(d, dict):
                    q = d.get("q_text") or d.get("question") or d.get("text") or d.get("q"); push(k, q)
        else:
            for k, d in data.items():
                if isinstance(d, dict):
                    q = d.get("q_text") or d.get("question") or d.get("text") or d.get("q"); push(k, q)
                elif isinstance(d, str):
                    push(k, d)
    elif isinstance(data, (list, tuple)):
        for it in data:
            if isinstance(it, dict):
                k = it.get("id") or it.get("qid") or it.get("uid")
                q = it.get("q_text") or it.get("question") or it.get("text") or it.get("q")
                push(k, q)
            elif isinstance(it, (list, tuple)) and len(it) >= 2:
                push(it[0], it[1])
    if not out: raise RuntimeError(f"No question text found in PKL: {pkl_path}")
    return out

def load_id2emb_pack(pth_path: str):
    obj = safe_torch_load(pth_path, map_location="cpu", prefer_weights_only=False)
    if not isinstance(obj, dict): raise RuntimeError(f"[ERR] Unexpected format: {type(obj)}")
    return {_as_str(k): v for k, v in obj.items()}

def stack_texts_embs(id2q, id2pack):
    ids = sorted(set(id2q.keys()) & set(id2pack.keys()))
    assert ids, "No overlapping ids between pkl and pth."
    texts = [id2q[i] for i in ids]
    embs  = torch.stack([id2pack[i]["q_emb"].float().squeeze() for i in ids], dim=0)
    return texts, embs, ids

def _sha1_list(str_list: List[str]) -> str:
    h = hashlib.sha1(); h.update("\n".join(str_list).encode("utf-8")); return h.hexdigest()

def apply_simple_stop(texts, stopset=None, min_token_len=2):
    try:
        from gensim.utils import simple_preprocess
    except Exception:
        import re
        def simple_preprocess(s, deacc=True):
            s = s.lower()
            if deacc: s = re.sub(r"[^a-z0-9\s_]+", " ", s)
            return [w for w in s.split() if w]
    if stopset is None:
        stopset = {
            "the","a","an","of","and","to","in","on","for","with","from","by",
            "is","are","was","were","be","been","being",
            "this","that","these","those",
        }
    out = []
    for t in texts:
        toks = simple_preprocess(t, deacc=True)
        toks = [w for w in toks if (w not in stopset and len(w) >= min_token_len)]
        out.append(" ".join(toks))
    return out

@torch.no_grad()
def build_G_from_dictionary(
    dictionary,
    device,
    model_name="Alibaba-NLP/gte-large-en-v1.5",
    cache_path=None,
    batch_size=256,
    max_length=8,
    pooling="cls",
    replace_underscore=True,
):
    id2token = {i: t for t, i in dictionary.token2id.items()}
    vocab_raw = [id2token[i] for i in range(len(id2token))]
    vocab_enc = [t.replace("_", " ") if replace_underscore else t for t in vocab_raw]

    meta_now = {
        "vocab_size": len(vocab_raw),
        "vocab_raw_sha1": _sha1_list(vocab_raw),
        "vocab_enc_sha1": _sha1_list(vocab_enc),
        "model_name": model_name,
        "max_length": max_length,
        "pooling": pooling,
        "normalize": True,
    }

    if cache_path and os.path.exists(cache_path):
        obj = safe_torch_load(cache_path, map_location=device, prefer_weights_only=False)
        if isinstance(obj, dict) and "G" in obj and "meta" in obj:
            Gc, meta = obj["G"], obj["meta"]
            same = (
                meta.get("vocab_size")==meta_now["vocab_size"] and
                meta.get("vocab_raw_sha1")==meta_now["vocab_raw_sha1"] and
                meta.get("vocab_enc_sha1")==meta_now["vocab_enc_sha1"] and
                meta.get("model_name")==meta_now["model_name"] and
                meta.get("max_length")==meta_now["max_length"] and
                meta.get("pooling")==meta_now["pooling"] and
                bool(meta.get("normalize", True)) is True
            )
            print(f"[G-cache] exact match = {same} (pooling={pooling})")
            if same:
                return F.normalize(Gc.to(device), p=2, dim=1)
            else:
                print("[INFO] G-cache meta mismatch, rebuilding")
        elif isinstance(obj, torch.Tensor):
            print("[WARN] Legacy G-cache format (no metadata). Rebuild recommended.")
        else:
            print("[INFO] Unknown G-cache format, rebuilding")

    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    enc = AutoModel.from_pretrained(model_name, trust_remote_code=True).to(device).eval()

    embs = []
    with torch.inference_mode():
        for s in range(0, len(vocab_enc), batch_size):
            batch = vocab_enc[s:s+batch_size]
            bt = tok(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
            out = enc(**bt)
            if pooling == "mean":
                last = out.last_hidden_state
                mask = bt["attention_mask"].unsqueeze(-1)
                vec = (last * mask).sum(1) / mask.sum(1).clamp_min(1)
            elif pooling == "pooler" and hasattr(out, "pooler_output") and out.pooler_output is not None:
                vec = out.pooler_output
            else:
                vec = out.last_hidden_state[:, 0]
            vec = F.normalize(vec, p=2, dim=1)
            embs.append(vec.detach())
    G = torch.cat(embs, dim=0)

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        torch.save({"G": G.cpu(), "meta": meta_now}, cache_path)

    return F.normalize(G.to(device), p=2, dim=1)

def compute_idf_vec(dictionary, gamma: float = 0.7) -> torch.Tensor:
    N = max(1, dictionary.num_docs)
    idf = torch.zeros(len(dictionary), dtype=torch.float32)
    for token_id, df in dictionary.dfs.items():
        val = math.log((N + 1.0) / (df + 1.0))
        idf[token_id] = max(0.0, val)
    if gamma is not None and gamma != 1.0:
        idf = idf.pow(float(gamma))
    idf = torch.clamp(idf, min=1e-6)
    return idf


@dataclass
class RunCfg:
    name: str
    num_epochs: int = 500
    batch_size: int = 256
    n_topic: int = 12
    lr: float = 6e-4
    num_proj: int = 2000
    lambda_ot: float = 3.0
    decoder_type: str = "mlp"
    basis_simplex: bool = False
    dropout: float = 0.1

    dec_lr_mul: float = 10.0
    dec_lr_max: float = 3e-3
    lr_warm_epochs: int = 3

    tau_w: float = 1.3
    theta_temp: float = 0.8
    tau_rec_start: float = 1.3
    tau_rec_end:   float = 0.6
    tau_rec_warm_epochs: int = 8

    alpha_pbow: float = 0.6
    alpha_warm_epochs: int = 8
    tau_g: float = 0.07

    tau_g_start: Optional[float] = None
    tau_g_end:   Optional[float] = None
    tau_g_warm_epochs: int = 0

    lam_warm_epochs: int = 10

    use_topk_mask: bool = True
    topk_mask_k: int = 128

    g_pooling: str = "cls"

    use_cosine: bool = True
    eta_min: float = 3e-5
    early_stop: bool = True
    patience: int = 10
    min_delta: float = 5e-4

    use_simple_stop: bool = True
    dict_no_below: int = 1
    dict_no_above: float = 0.95
    dict_keep_n: Optional[int] = None

    weight_ce_by_idf: bool = False
    idf_gamma: float = 0.7

    lambda_div: float = 0.0
    lambda_ent: float = 0.0
    lambda_usage: float = 0.0
    ner_drop_person: bool = False


CFG = RunCfg(
    name="K16_P6k_L1.8_A0.80_Tg0.04_Tth0.65_IDF1.2_tk32_gMEAN_noAbv88_lrdecx8",
    n_topic=16, num_proj=6000, lambda_ot=1.8,
    alpha_pbow=0.80, tau_g=0.04, theta_temp=0.65,
    weight_ce_by_idf=True, idf_gamma=1.2,
    use_topk_mask=True, topk_mask_k=32,
    g_pooling="mean", dict_no_above=0.88,
    dec_lr_mul=8, dec_lr_max=7e-3,
)


def _sched_tau_g(cfg: RunCfg, ep: int) -> float:
    if cfg.tau_g_warm_epochs and cfg.tau_g_start is not None and cfg.tau_g_end is not None:
        prog = min(1.0, ep / max(1, cfg.tau_g_warm_epochs))
        return cfg.tau_g_start + (cfg.tau_g_end - cfg.tau_g_start) * prog
    return cfg.tau_g


class EarlyStopper:
    def __init__(self, patience=10, min_delta=5e-4):
        self.patience=patience; self.min_delta=min_delta
        self.best=float("inf"); self.count=0; self.should_stop=False
        self.best_state=None
    def step(self, metric: float, model):
        if metric < (self.best - self.min_delta):
            self.best = metric; self.count = 0
            self.best_state = {k: v.cpu().clone() for k, v in model.wae.state_dict().items()}
        else:
            self.count += 1
            if self.count >= self.patience: self.should_stop=True


@torch.no_grad()
def eval_mean_total(val_loader, model, G, cfg: RunCfg, device,
                    tau_rec: float, lam: float, idf_vec: Optional[torch.Tensor],
                    tau_g_eff: float, alpha_eff: float) -> float:
    model.wae.eval()
    totals = []
    for batch in val_loader:
        _, bows, embs_b = batch
        bows = bows.to(device); embs_b = embs_b.to(device)

        x_reconst, z = model.wae(embs_b)

        t = bows / (bows.sum(dim=1, keepdim=True) + 1e-8)
        qn  = F.normalize(embs_b, p=2, dim=1)
        sim = qn @ G.t()
        t_hat = F.softmax(sim / tau_g_eff, dim=1)
        t = (1 - alpha_eff) * t + alpha_eff * t_hat

        if cfg.weight_ce_by_idf and idf_vec is not None:
            w = idf_vec.to(device).unsqueeze(0)
            t = t * w
            t = t / t.sum(dim=1, keepdim=True).clamp_min(1e-8)

        if cfg.use_topk_mask and cfg.topk_mask_k > 0:
            k = min(cfg.topk_mask_k, t.size(1)-1)
            if k > 0:
                _, idx = t.topk(k, dim=1)
                mask = torch.zeros_like(t).scatter(1, idx, 1.0)
                eps = 1e-6
                t = (t * mask) + eps
                t = t / t.sum(dim=1, keepdim=True)

        logits = x_reconst / tau_rec
        logp   = F.log_softmax(logits, dim=1)
        rec    = -(t * logp).sum(dim=1).mean()

        theta_prior = model.wae.sample(batch_size=z.size(0)).to(device)
        ot = model.wae.sp_swd_loss(z, theta_prior, num_projections=cfg.num_proj, device=device, p=2)

        total = rec + lam * ot
        totals.append(float(total.item()))
    model.wae.train()
    return float(np.mean(totals)) if totals else float("inf")


def run_one(cfg: RunCfg, pkl: str, pth: str, g_cache: str, out_root: str, device: str, seed=42, topk=10):
    set_seed(seed)
    out_dir = out_root; os.makedirs(out_dir, exist_ok=True)
    print(f"\n========== Run: {cfg.name} ==========")

    id2q = load_id2q_from_pkl(pkl); id2pack = load_id2emb_pack(pth)
    texts, embs, ids = stack_texts_embs(id2q, id2pack)

    texts_for_dict = apply_simple_stop(texts) if cfg.use_simple_stop else texts

    train_ds, _, dictionary = build_unified_topic_datasets(
        train_texts=texts_for_dict,
        test_texts=None,
        emb_train=embs,
        shared=False,
        dict_no_below=cfg.dict_no_below,
        dict_no_above=cfg.dict_no_above,
        dict_keep_n=cfg.dict_keep_n,
    )
    os.makedirs(out_dir, exist_ok=True)
    try:
        dictionary.save(os.path.join(out_dir, "dictionary.dict"))
    except Exception as e:
        print(f"[WARN] dictionary.save failed: {e}")
    id2tok = {int(v): k for k, v in dictionary.token2id.items()}
    import json, hashlib
    def _sha1_list(lst):
        h = hashlib.sha1(); h.update("\n".join(lst).encode("utf-8")); return h.hexdigest()

    vocab_list = [id2tok[i] for i in range(len(id2tok))]
    meta = {
        "vocab_size": len(vocab_list),
        "vocab_raw_sha1": _sha1_list(vocab_list),
        "note": "indices must align with beta.npy rows' V dimension and G.pt rows",
    }
    with open(os.path.join(out_dir, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump({"id2tok": id2tok, "meta": meta}, f, ensure_ascii=False, indent=2)


    n = len(train_ds)
    n_val = max(min(int(n * 0.1), 5000), 256)
    n_tr  = n - n_val
    tr_ds, val_ds = random_split(train_ds, [n_tr, n_val], generator=torch.Generator().manual_seed(seed))

    G = build_G_from_dictionary(
        dictionary, device,
        model_name="Alibaba-NLP/gte-large-en-v1.5",
        cache_path=g_cache, batch_size=256, max_length=8,
        pooling=cfg.g_pooling, replace_underscore=True
    )

    idf_vec = compute_idf_vec(dictionary, gamma=cfg.idf_gamma) if cfg.weight_ce_by_idf else None

    model = S2WTM_Flex(
        mode="emb",
        emb_dim=train_ds.embs.shape[1],
        bow_dim=len(dictionary),
        n_topic=cfg.n_topic,
        learning_rate=cfg.lr,
        num_epochs=cfg.num_epochs,
        batch_size=cfg.batch_size,
        num_projections=cfg.num_proj,
        beta=cfg.lambda_ot,
        loss_type="sph_sw",
        dist="unif_sphere",
        decoder_type=cfg.decoder_type,
        basis_simplex=cfg.basis_simplex,
        tau_w=cfg.tau_w,
        temperature=cfg.theta_temp,
        dropout=cfg.dropout,
        proj_type="linear",
        log_every=1000,
        learnable_temp=False,
    )
    with torch.no_grad():
        raw_tau = math.log(math.exp(cfg.theta_temp) - 1.0)
        model.wae._raw_temp.copy_(torch.tensor(raw_tau, device=model.wae._raw_temp.device))

    enc_params = list(model.wae.encoder.parameters()) + list(model.wae.proj.parameters())
    dec_params = [model.wae.topic_word_logits] if model.wae.decoder_type=="basis" else list(model.wae.decoder.parameters())

    dec_lr = min(cfg.lr * cfg.dec_lr_mul, cfg.dec_lr_max)
    opt = torch.optim.Adam(
        [{"params": enc_params, "lr": cfg.lr,   "weight_decay": 1e-5},
         {"params": dec_params, "lr": dec_lr,   "weight_decay": 0.0}],
        eps=1e-6,
    )

    from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
    if cfg.use_cosine:
        if cfg.lr_warm_epochs > 0:
            warmup = LinearLR(opt, start_factor=1/3, end_factor=1.0, total_iters=cfg.lr_warm_epochs)
            cosine = CosineAnnealingLR(opt, T_max=max(1, cfg.num_epochs - cfg.lr_warm_epochs), eta_min=cfg.eta_min)
            scheduler = SequentialLR(opt, schedulers=[warmup, cosine], milestones=[cfg.lr_warm_epochs])
        else:
            scheduler = CosineAnnealingLR(opt, T_max=cfg.num_epochs, eta_min=cfg.eta_min)
    else:
        scheduler = None

    tr_loader = DataLoader(tr_ds, batch_size=cfg.batch_size, shuffle=True,
                           num_workers=2, persistent_workers=True, prefetch_factor=2,
                           pin_memory=torch.cuda.is_available(), collate_fn=tr_ds.dataset.collate_fn_emb if hasattr(tr_ds, "dataset") else train_ds.collate_fn_emb)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=2, persistent_workers=True, prefetch_factor=2,
                            pin_memory=torch.cuda.is_available(), collate_fn=val_ds.dataset.collate_fn_emb if hasattr(val_ds, "dataset") else train_ds.collate_fn_emb)

    early = EarlyStopper(patience=cfg.patience, min_delta=cfg.min_delta) if cfg.early_stop else None

    step=0; history=[]; best_epoch=-1
    model.wae.train()

    for ep in range(cfg.num_epochs):
        prog_rec = min(1.0, ep / max(1, cfg.tau_rec_warm_epochs)) if cfg.tau_rec_warm_epochs>0 else 1.0
        tau_rec = cfg.tau_rec_start + (cfg.tau_rec_end - cfg.tau_rec_start) * prog_rec

        prog_alpha = min(1.0, ep / max(1, cfg.alpha_warm_epochs)) if cfg.alpha_warm_epochs>0 else 1.0
        alpha_sched = cfg.alpha_pbow * prog_alpha

        prog_lam = min(1.0, (ep+1) / max(1, cfg.lam_warm_epochs)) if cfg.lam_warm_epochs>0 else 1.0
        lam = cfg.lambda_ot * prog_lam

        tau_g_eff = _sched_tau_g(cfg, ep)

        totals=[]
        for batch in tr_loader:
            step += 1; opt.zero_grad()
            _, bows, embs_b = batch
            bows = bows.to(device); embs_b = embs_b.to(device)

            x_reconst, z = model.wae(embs_b)

            t = bows / (bows.sum(dim=1, keepdim=True) + 1e-8)
            qn  = F.normalize(embs_b, p=2, dim=1)
            sim = qn @ G.t()
            t_hat = F.softmax(sim / tau_g_eff, dim=1)
            t = (1 - alpha_sched) * t + alpha_sched * t_hat

            if cfg.weight_ce_by_idf and idf_vec is not None:
                w = idf_vec.to(device).unsqueeze(0)
                t = t * w
                t = t / t.sum(dim=1, keepdim=True).clamp_min(1e-8)

            if cfg.use_topk_mask and cfg.topk_mask_k > 0:
                k = min(cfg.topk_mask_k, t.size(1)-1)
                if k > 0:
                    _, idx = t.topk(k, dim=1)
                    mask = torch.zeros_like(t).scatter(1, idx, 1.0)
                    eps = 1e-6
                    t = (t * mask) + eps
                    t = t / t.sum(dim=1, keepdim=True)

            logits = x_reconst / tau_rec
            logp   = F.log_softmax(logits, dim=1)
            rec    = -(t * logp).sum(dim=1).mean()

            theta_prior = model.wae.sample(batch_size=z.size(0)).to(device)
            ot = model.wae.sp_swd_loss(z, theta_prior, num_projections=cfg.num_proj, device=device, p=2)

            total = rec + lam * ot
            total.backward()
            torch.nn.utils.clip_grad_norm_(enc_params, 5.0)
            torch.nn.utils.clip_grad_norm_(dec_params, 2.0)
            opt.step()

            if step % 50 == 0:
                with torch.no_grad():
                    phi_prob = logp.exp()
                    Ht   = -(t * (t.clamp_min(1e-9)).log()).sum(1).mean()
                    Hphi = -(phi_prob * phi_prob.clamp_min(1e-9).log()).sum(1).mean()
                    num = (t * phi_prob).sum(1)
                    den = (t.norm(p=2, dim=1) * phi_prob.norm(p=2, dim=1)).clamp_min(1e-8)
                    cos_tp = (num/den).mean()
                    _, top_t = t.topk(10, dim=1); _, top_p = phi_prob.topk(10, dim=1)
                    overlap = (top_t.unsqueeze(-1) == top_p.unsqueeze(-2)).any(-1).float().mean()
                    lr0 = opt.param_groups[0]["lr"]
                print(f"[ep {ep+1} | step {step}] rec={rec.item():.4f} ot={ot.item():.4f} total={total.item():.4f} "
                      f"| H(t)≈{Ht.item():.3f} H(φ)≈{Hphi.item():.3f} cos≈{cos_tp.item():.3f} Ovl@10≈{overlap.item():.3f} "
                      f"τ_rec={tau_rec:.2f} α={alpha_sched:.2f} λ={lam:.2f} τ_g={tau_g_eff:.3f} lr={lr0:.2e}")

            totals.append(float(total.item()))

        mean_total_tr=float(np.mean(totals))
        mean_total_val = eval_mean_total(val_loader, model, G, cfg, device,
                                          tau_rec, lam, idf_vec, tau_g_eff, alpha_eff=alpha_sched)
        print(f"[epoch {ep+1}] train: {mean_total_tr:.6f} | val: {mean_total_val:.6f}")

        if scheduler is not None:
            scheduler.step()

        history.append(mean_total_val)
        if early:
            early.step(mean_total_val, model)
            if early.should_stop:
                print(f"[EARLY STOP] epoch {ep+1}, best val mean total={early.best:.6f}")
                best_epoch = ep + 1 - early.count
                if early.best_state is not None:
                    model.wae.load_state_dict(early.best_state)
                break

    if best_epoch < 0: best_epoch = len(history) if history else cfg.num_epochs

    os.makedirs(out_root, exist_ok=True)
    torch.save({"net": model.wae.state_dict(), "config": asdict(cfg)}, os.path.join(out_dir, "ckpt.pt"))
    theta = model.get_doc_topic_distribution(train_ds)
    beta  = model.get_topic_word_dist(normalize=True)
    np.save(os.path.join(out_dir, "theta_train.npy"), theta)
    np.save(os.path.join(out_dir, "beta.npy"), beta)

    id2token = {v: k for k, v in dictionary.token2id.items()}
    custom_stop = ["the","a","an","of","and","to","in","is","are"]
    topics = model.show_topic_words(dictionary, topK=10, hide_stopwords=custom_stop)
    with open(os.path.join(out_dir, f"topics_top10.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["topic_id", "top_words"])
        for k, words in enumerate(topics):
            w.writerow([k, " ".join(words)])
    with open(os.path.join(out_dir, f"topics_top10.jsonl"), "w", encoding="utf-8") as f:
        for k, words in enumerate(topics):
            f.write(json.dumps({"topic_id": k, "top_words": words}, ensure_ascii=False) + "\n")

    return {"run": cfg.name, "out_dir": out_dir, "best_epoch": best_epoch,
            "final_val_mean_total": history[-1] if history else float("inf")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-d", "--dataset", required=True, choices=DATASETS)
    args = ap.parse_args()
    paths = get_paths(args.dataset)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    try: mp.set_start_method("spawn", force=True)
    except RuntimeError: pass

    set_seed(SEED)
    summary = run_one(CFG, paths["processed_train"], paths["emb_train"], paths["g_cache"],
                      paths["intent_selector"], device, SEED)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    with open(os.path.join(paths["intent_selector"], "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
