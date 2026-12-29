import os

DATASETS = ["webqsp", "cwq"]
SEED = 42
TEXT_ENCODER = "gte-large-en-v1.5"
LLM_NAME = "meta-llama/Meta-Llama-3.1-8B-Instruct"
OUTPUT_ROOT = "runs"

INTENT_SELECTION = {
    "webqsp": dict(cum_threshold=0.4, min_k=1, max_k=4),
    "cwq": dict(cum_threshold=0.3, min_k=1, max_k=5),
}

RETRIEVER_PRETRAIN = dict(
    grad_to_beta=False,
    pattern_div_weight=0.4,
    pattern_k=100,
    pattern_temp=0.1,
    consensus_log_k_each=32,
)

JOINT = dict(
    epochs=20,
    patience=3,
    gradient_accumulation_steps=8,
    per_intent_total=150,
    end_to_end=True,
    freeze_retriever_epochs=0,
    train_selector_after=0,
    grad_to_beta=True,
    rho_ret=0.5,
    rho_llm=0.5,
    rank_weight=0.5,
    diversity_weight=0.2,
    use_pattern_div=True,
    pattern_div_weight=0.4,
    pattern_k=100,
    pattern_temp=0.1,
    pattern_use_pos_mask=True,
    pattern_cap=None,
    use_consensus_bias=True,
    emphasis_mode="all",
    emphasis_beta=1.0,
    lr_retriever=3e-5,
    lr_projector=5e-6,
    lr_llm=1e-5,
    lr_prompt=1e-5,
    lr_selector=1e-6,
    test_split="test",
    gen_max_new_tokens=64,
    fixed_total_test=100,
)

ADPO = dict(
    lr_llm=1e-6,
    dpo_epochs=1,
    dpo_beta=0.01,
    dpo_sft_weight=0.1,
    dpo_margin=0.02,
    dpo_tau_f1=0.02,
    dpo_tau_logp=2.0,
    dpo_plain_sft_scale=0.5,
    dpo_tie_sft_scale=0.1,
    dpo_skip_ties=True,
    dpo_eval_max_new_tokens=48,
    dpo_logp_max_len=64,
    dpo_sft_max_len=64,
    dpo_debug_n=10,
    dpo_max_steps=0,
)


def get_paths(dataset):
    root = os.path.join(OUTPUT_ROOT, dataset)
    return dict(
        processed_train=f"data_files/{dataset}/processed/train.pkl",
        emb_train=f"data_files/{dataset}/emb/{TEXT_ENCODER}/train.pth",
        retriever_config=f"configs/retriever/{dataset}.yaml",
        intent_selector=os.path.join(root, "intent_selector"),
        g_cache=os.path.join(root, "intent_selector", "G.pt"),
        retriever=os.path.join(root, "retriever"),
        retriever_ckpt=os.path.join(root, "retriever", "best.pth"),
        joint=os.path.join(root, "joint"),
        adpo=os.path.join(root, "adpo"),
    )
