# TARD

Official implementation of **TARD** for multi-hop knowledge graph question answering (KGQA).

<img width="2050" height="1016" alt="TARD overview" src="https://github.com/user-attachments/assets/8d3870e2-e67f-4b74-9835-b83d4a5bd594" />

TARD trains three components end-to-end:

- an **Intent Selector** that infers the latent intents (topics) of a question,
- a **Multi-Intent Retriever** that scores KG triples separately for each selected intent, and
- an **LLM reasoner** (Llama-3.1-8B-Instruct + LoRA) that answers from the retrieved and emphasized triples.

The LLM is then refined with **Adaptive DPO (ADPO)**, which applies preference learning only on samples where the intent-emphasized context actually improves the answer over the plain context.

## Contents

- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Step 1. Data preparation and embedding pre-computation](#step-1-data-preparation-and-embedding-pre-computation)
- [Step 2. Intent Selector training](#step-2-intent-selector-training)
- [Step 3. Joint training (Intent Selector + Retriever + LLM)](#step-3-joint-training-intent-selector--retriever--llm)
- [Step 4. Adaptive DPO](#step-4-adaptive-dpo)
- [Step 5. Evaluation](#step-5-evaluation)
- [Acknowledgements](#acknowledgements)

## Repository structure

```
TARD/
├── emb.py                     # Step 1: question / entity / relation embeddings
├── train_intent_selector.py   # Step 2: Intent Selector (spherical sliced-Wasserstein topic model)
├── train_joint.py             # Step 3-4: joint training and Adaptive DPO
├── scoring.py                 # Step 5: Hit@1 / F1 / precision / recall
├── configs/
│   ├── emb/                   # embedding configs (webqsp, cwq)
│   └── retriever/             # retriever / joint-training configs (webqsp, cwq)
├── requirements/
└── src/
    ├── model/
    │   ├── Intent_selector/           # S2WTM topic model (WAE encoder / decoder)
    │   ├── intent_selectors_gumbel_ste.py   # Gumbel-Top-k + STE intent selection
    │   ├── retriever_multi_e2e_2.py   # Multi-Intent Retriever
    │   └── text_encoders/             # gte-large-en-v1.5
    ├── training/adpo.py       # Adaptive DPO
    ├── dataset/               # embedding / retriever datasets
    ├── prompt.py, selection.py, inference.py, metrics.py
    └── utils/losses.py
```

## Installation

We use two conda environments: one for the text encoder and one for training.

```bash
# (a) text encoder (Step 1)
conda create -n gte_large_en_v1-5 python=3.10 -y
conda activate gte_large_en_v1-5
pip install -r requirements/gte_large_en_v1-5.txt
pip install -U xformers --index-url https://download.pytorch.org/whl/cu121

# (b) training (Steps 2-5)
conda create -n tard python=3.10 -y
conda activate tard
pip install -r requirements/tard.txt
```

Steps 3 and 4 load `meta-llama/Meta-Llama-3.1-8B-Instruct` from the Hugging Face Hub. Request access to the model and export your token:

```bash
export HF_TOKEN=<your Hugging Face token>
```

All commands below are run from the repository root.

## Step 1. Data preparation and embedding pre-computation

We use the WebQSP and CWQ datasets released with RoG (`rmanluo/RoG-webqsp`, `rmanluo/RoG-cwq`), which are downloaded automatically from the Hugging Face Hub.

Place the entity identifier file of each dataset (`entity_identifiers.txt`, as released with [SubgraphRAG](https://github.com/Graph-COM/SubgraphRAG)) at:

```
data_files/webqsp/entity_identifiers.txt
data_files/cwq/entity_identifiers.txt
```

Then pre-compute question, entity and relation embeddings with `gte-large-en-v1.5`:

```bash
conda activate gte_large_en_v1-5
python emb.py -d webqsp      # or: -d cwq
```

This writes

```
data_files/<dataset>/processed/{train,val,test}.pkl
data_files/<dataset>/emb/gte-large-en-v1.5/{train,val,test}.pth
```

## Step 2. Intent Selector training

The Intent Selector learns topic-level latent intents of questions from the pre-computed question embeddings.

```bash
conda activate tard
D=webqsp   # or cwq

python train_intent_selector.py \
  --train_pkl data_files/$D/processed/train.pkl \
  --train_pth data_files/$D/emb/gte-large-en-v1.5/train.pth \
  --val_pkl   data_files/$D/processed/val.pkl \
  --val_pth   data_files/$D/emb/gte-large-en-v1.5/val.pth \
  --g_cache   artifacts/intent_selector/$D/G.pt \
  --out       artifacts/intent_selector/$D
```

The default hyperparameters are the ones used in the paper (16 topics, see `python train_intent_selector.py -h`).
The output directory contains `ckpt.pt`, `beta.npy`, `vocab.json`, `dictionary.dict` and `topics_top10.jsonl`; `G.pt` caches the vocabulary embeddings.

## Step 3. Joint training (Intent Selector + Retriever + LLM)

The Intent Selector, Multi-Intent Retriever and LLM (LoRA) are trained jointly end-to-end.

```bash
python train_joint.py \
  --config configs/retriever/$D.yaml \
  --intent_run_dir artifacts/intent_selector/$D \
  --g_cache artifacts/intent_selector/$D/G.pt \
  --end_to_end --grad_to_beta --use_consensus_bias \
  --emphasis_beta 1 --pattern_div_weight 0.4 --per_intent_total 150 \
  --tau_gumbel 0.5 --epochs 20 --patience 3 \
  --save_dir runs/$D/joint \
  --do_test --test_output runs/$D/joint/predictions.jsonl
```

The best checkpoint (by validation loss) is saved to `runs/$D/joint/best_loss/`, and test predictions to `runs/$D/joint/predictions_best_loss.jsonl`.
Optionally, `--retriever_ckpt <path>` warm-starts the retriever from a pretrained checkpoint of the same architecture (intent embeddings are re-initialized).

## Step 4. Adaptive DPO

ADPO refines the LLM on top of the joint checkpoint. The retriever, projector, prompt module and Intent Selector are frozen.

```bash
python train_joint.py \
  --config configs/retriever/$D.yaml \
  --load_from_joint --joint_dir runs/$D/joint/best_loss \
  --epochs 0 \
  --use_adaptive_dpo \
  --dpo_epochs 1 --dpo_beta 0.01 --dpo_sft_weight 0.1 --dpo_tau_logp 2.0 \
  --save_dir runs/$D/adpo \
  --do_test --test_output runs/$D/adpo/predictions.jsonl
```

For each training sample, ADPO compares the answers generated from the intent-emphasized (weighted) context and the plain context:

| Case | Update |
|---|---|
| weighted better | DPO (weighted ≻ plain) + SFT on the weighted context |
| plain better | no DPO; weak SFT on the weighted context (`--dpo_plain_sft_scale`) |
| tie | skipped if the log-prob gap is below `--dpo_tau_logp`, otherwise very weak SFT (`--dpo_tie_sft_scale`) |

The LoRA adapter is saved to `runs/$D/adpo/dpo_final/lora_dpo`, per-epoch statistics to `runs/$D/adpo/adpo_stats.jsonl`, and test predictions (frozen joint modules + ADPO adapter) to `runs/$D/adpo/predictions_dpo_final.jsonl`.
Adding `--use_adaptive_dpo` to the Step 3 command runs joint training and ADPO in a single process.

## Step 5. Evaluation

```bash
python scoring.py runs/$D/adpo/predictions_dpo_final.jsonl $D
```

This reports Hit@1, macro / micro F1, precision and recall.

## Acknowledgements

The data processing, embedding pre-computation and retriever backbone build on [SubgraphRAG](https://github.com/Graph-COM/SubgraphRAG), and the datasets are from [RoG](https://github.com/RManLuo/reasoning-on-graphs). We thank the authors for releasing their code and data.
