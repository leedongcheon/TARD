# TARD: Diversifying Differentiable Graph Retrieval with Topic-Adaptive Multi-Intent Learning

Official implementation of **TARD** (WWW 2026).

<img width="2050" height="1016" alt="TARD overview" src="https://github.com/user-attachments/assets/8d3870e2-e67f-4b74-9835-b83d4a5bd594" />

TARD is an end-to-end retrieval-augmented generation framework for knowledge graph question answering (KGQA). A topic-model–based intent selector infers the latent intents of a question, an intent-aware retriever retrieves a diverse set of triples per intent, and the LLM reader is trained jointly with the retriever through differentiable triple selection. A final Adaptive DPO stage teaches the reader when to rely on cross-intent consensus.

## Overview

| Stage | Component | Script |
|---|---|---|
| 0 | Text embedding pre-computation | `precompute_embeddings.py` |
| 1 | Intent selector (S2WTM topic model) | `train_intent_selector.py` |
| 2 | Intent-aware retriever pretraining | `train_retriever.py` |
| 3 | End-to-end joint training (retriever + LLM reader) | `train_end_to_end.py --stage joint` |
| 4 | Adaptive DPO | `train_end_to_end.py --stage adpo` |
| – | Evaluation | `evaluate.py` |

## Repository structure

```
.
├── precompute_embeddings.py        # Stage 0
├── train_intent_selector.py        # Stage 1
├── train_retriever.py              # Stage 2
├── train_end_to_end.py             # Stage 3 (joint) and Stage 4 (ADPO)
├── evaluate.py                     # Hit / F1 evaluation
├── configs/
│   ├── emb/gte-large-en-v1.5/{webqsp,cwq}.yaml
│   └── retriever/{webqsp,cwq}.yaml
├── requirements/
│   ├── gte_large_en_v1-5.txt       # environment for Stage 0
│   └── tard.txt                    # environment for Stages 1-4
└── src/
    ├── settings.py                 # hyperparameters and output paths of all stages
    ├── config/                     # YAML loaders
    ├── dataset/                    # data processing and retrieval datasets
    ├── setup.py                    # seeding / device utilities
    └── model/
        ├── text_encoders/          # gte-large-en-v1.5 wrapper
        ├── topic_model/            # S2WTM (WAE + spherical sliced Wasserstein)
        ├── intent_selector.py      # intent selection from the topic model
        └── intent_aware_retriever.py
```

## Installation

Stage 0 uses the environment of the text encoder; Stages 1-4 use the main environment.

```bash
conda create -n tard_emb python=3.10 -y
conda activate tard_emb
pip install -r requirements/gte_large_en_v1-5.txt
pip install torch torch-geometric

conda create -n tard python=3.10 -y
conda activate tard
pip install -r requirements/tard.txt
```

The reader is `meta-llama/Meta-Llama-3.1-8B-Instruct`. Request access on Hugging Face and export a token:

```bash
export HF_TOKEN=<your_huggingface_token>
```

## Data

We use the WebQSP and CWQ datasets released by [RoG](https://github.com/RManLuo/reasoning-on-graphs) (`rmanluo/RoG-webqsp`, `rmanluo/RoG-cwq`), which are downloaded automatically from the Hugging Face Hub.

Place the entity identifier file of each dataset (`entity_identifiers.txt`, as released with [SubgraphRAG](https://github.com/Graph-COM/SubgraphRAG)) at:

```
data_files/webqsp/entity_identifiers.txt
data_files/cwq/entity_identifiers.txt
```

## Training

Every script takes only the dataset (`-d webqsp` or `-d cwq`). All hyperparameters are fixed in `src/settings.py`, and each stage reads the outputs of the previous stage from `runs/<dataset>/`. Use `CUDA_VISIBLE_DEVICES` to choose the GPU.

```bash
# Stage 0: text embeddings (environment: tard_emb)
python precompute_embeddings.py -d webqsp

# Stage 1: intent selector
python train_intent_selector.py -d webqsp

# Stage 2: intent-aware retriever pretraining
python train_retriever.py -d webqsp

# Stage 3 + Stage 4: end-to-end joint training, then Adaptive DPO
python train_end_to_end.py -d webqsp

# Evaluation
python evaluate.py runs/webqsp/adpo/predictions_dpo_final.jsonl webqsp
```

`train_end_to_end.py` runs Stage 3 and then Stage 4 by default. A single stage can be run with `--stage joint` or `--stage adpo` (Stage 4 starts from the Stage 3 output in `runs/<dataset>/joint/`).

| Stage | Output |
|---|---|
| 0 | `data_files/<dataset>/processed/`, `data_files/<dataset>/emb/gte-large-en-v1.5/` |
| 1 | `runs/<dataset>/intent_selector/` |
| 2 | `runs/<dataset>/retriever/best.pth` (best validation Recall@100) |
| 3 | `runs/<dataset>/joint/best_loss/` (lowest validation loss), test predictions `runs/<dataset>/joint/predictions_best_loss.jsonl` |
| 4 | `runs/<dataset>/adpo/dpo_final/lora_dpo/`, test predictions `runs/<dataset>/adpo/predictions_dpo_final.jsonl` |

In Stage 4 only the LoRA adapter of the reader is updated; the retriever, projector, prompt module and intent selector are frozen. We report Hit (whether any predicted answer matches a gold answer) and macro F1.

## Hyperparameters

The values below are set in `src/settings.py`.

| | WebQSP | CWQ |
|---|---|---|
| Cumulative threshold γ | 0.4 | 0.3 |
| (k_min, k_max) | (1, 4) | (1, 5) |
| ρ_decorr | 0.4 | 0.4 |
| ρ | 0.5 | 0.5 |
| LR: selector / retriever / LLM | 1e-6 / 3e-5 / 1e-5 | 1e-6 / 3e-5 / 1e-5 |
| Adaptive DPO: LLM LR / δ | 1e-6 / 0.02 | 1e-6 / 0.02 |

The reader uses LoRA (r = 8, α = 16, on `q_proj` and `v_proj`) on a 4-bit quantized Llama-3.1-8B-Instruct; the text encoder is `Alibaba-NLP/gte-large-en-v1.5`.

## Acknowledgements

The data processing, embedding pre-computation and retriever backbone build on [SubgraphRAG](https://github.com/Graph-COM/SubgraphRAG), and the datasets are from [RoG](https://github.com/RManLuo/reasoning-on-graphs). We thank the authors for releasing their code and data.
