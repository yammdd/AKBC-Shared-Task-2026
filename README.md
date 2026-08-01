# From Weights to Knowledge Bases: Eliciting Parametric Knowledge from Language Models via Structured Reasoning

Official repository for our submission to the **[AKBC / LM-KBC Shared Task 2026](https://lm-kbc.github.io/challenge2026/)** (co-located with EMNLP 2026).

This task evaluates **closed-book knowledge base construction (KBC)**: given a `(subject, relation)` pair, the system must predict the *complete* set of object entities—which may be **empty ($\emptyset$), single (1), or many-valued ($N$)**—using strictly the model's parametric knowledge (**no RAG, no web search, no external data, no model fine-tuning**) under a **$\le 32$ B parameter budget**.

---

## 1. System Architecture at a Glance

Our system, **From Weights to Knowledge Bases**, operates a unified **Two-Stage Pipeline** powered by a single instruction-tuned model (**Mistral Small 24B Instruct**), executed at high throughput on **Kaggle Google Cloud TPU v5e-8** via a lightweight **vLLM API Server**.

![pipeline](assets/new-pipeline.png)

### Key Methodological Components:
1. **Stage 1 - Relation-Aware Evidence Generation**:
   - **Chronological Multi-Pass Retrieval (`awardWonBy`)**: 1 main pass + 5 decade-scoped queries ($T=0.7$) to maximize recall for large recipient lists.
   - **360-Degree Geographic Sweep (`countryLandBordersCountry`)**: Geographical persona inspecting North, South, East, and West to catch exclaves and small neighboring states.
   - **Step-by-Step CoT + Confidence (Abstention) Gate (`hasArea`, `hasCapacity`, `personHasCityOfDeath`, `companyTradesAtStockExchange`)**: Structured reasoning steps ending with an explicit `FINAL_ANSWER: [...]` or `FINAL_ANSWER: []` (when entities are living, unlisted, or without land borders).

2. **Stage 2 - Direct-Parsing & LLM Extraction**:
   - **83.7% Direct-Parsing Ratio**: 400 out of 478 validation records are parsed directly from the `FINAL_ANSWER: [...]` lines using regex algorithms, **eliminating over 80% of Stage 2 LLM extraction compute**.
   - **Fallback LLM Extractor**: Only unparsed or complex evidence (e.g. `awardWonBy` multi-pass evidence) is passed to Stage 2 LLM extraction.

3. **100% Clean Postprocessing (Zero Data Leakage)**:
   - Rule-based normalization: honorific prefix removal (*Dr.*, *Prof.*, *Sir*), bracketed annotation stripping, float/int regex extraction, and case-insensitive deduplication. No hardcoded city or exchange alias dictionaries.

---

## 2. Repository Structure

```
AKBC-SHARED-TASK-2026/
├── assets/
├── data/                             # train / val / test JSONL files
├── models-results                    # Model outputs
├── src/                              # Pipeline Source
│   ├── data_io.py                    # Loading dataset
│   ├── prompts.py                    # Relation-aware prompt templates & decade configs
│   ├── postprocess.py                # Regex extraction, clean_values, parse_final_answer
│   ├── generate_evidence.py          # Stage 1 CLI (Generative)
│   ├── extract.py                    # Stage 2 CLI (Direct-Parsing + LLM Extractor)
│   ├── language_model.py             # Loading model
│   ├── zero_shot.py                  # Single-prompt baseline evaluation CLI
│   └── vllm-model-serve.ipynb        # Model serving on vLLM TPU
├── evaluate.py                       # Official scorer (macro/micro P, R, F1)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 3. Installation & Setup

### Environment Setup
```bash
pip install -r requirements.txt
```

### High-Throughput Inference Setup (TPU v5e-8 / vLLM)
Launch a **vLLM API Server** on TPU using `src/vllm-model-serve.ipynb`:
```bash
# You will need the Cloudflare URL
https://xxxxxx.trycloudflare.com
```

---

## 4. Reproducing Results

Run all commands from within the `src/` directory:

```bash
cd src
```

### Step 0 - Zero-Shot Baseline

Run the zero-shot baseline on the validation set:

```bash
python zero_shot.py \
   -u https://xxxxxx.trycloudflare.com \
   -i ../data/val.jsonl \
   -o zero_shot.jsonl \
   -b 32
```

### Step 1 - Stage 1: Generate Evidence & CoT Reasoning

Run evidence generation across all 6 relations via batched TPU inference (`-b 32`):

```bash
python generate_evidence.py \
  -u https://xxxxxx.trycloudflare.com \
  -i ../data/val.jsonl \
  -o evidence_val.jsonl \
  -b 32
```

### Step 2 - Stage 2: Direct-Parsing & LLM Extraction

Extract predictions from generated evidence (automatically applying Direct-Parsing for $\approx 84\%$ of records):

```bash
python extract.py \
  -u https://xxxxxx.trycloudflare.com \
  -i ../data/val.jsonl \
  -e evidence_val.jsonl \
  -o predictions_val.jsonl \
  -b 32
```

### Step 3 — Official Evaluation

Evaluate predictions using the official evaluation script:

```bash
python ../evaluate.py -g ../data/val.jsonl -p predictions_val.jsonl
```

---

## 5. Experimental Results & Scorecard

### Main Two-Stage Pipeline Comparison (Validation Set)

| Relation | Baseline (Qwen3.5-9B) | Llama-3.1-8B | Gemma-2-9B-it | **Mistral-24B (Ours)** |
|---|:---:|:---:|:---:|:---:|
| `awardWonBy` | 0.101 | 0.203 | 0.122 | **0.237** |
| `companyTradesAtStockExchange` | 0.354 | 0.545 | 0.643 | **0.742** |
| `countryLandBordersCountry` | 0.665 | 0.871 | **0.971** | 0.960 |
| `hasArea` | 0.290 | 0.500 | 0.450 | **0.790** |
| `hasCapacity` | 0.180 | 0.220 | 0.170 | **0.310** |
| `personHasCityOfDeath` | 0.210 | 0.470 | 0.490 | **0.510** |
| **Overall Macro-F1** | **0.313** | **0.491** | **0.507** | **0.634** |

### Zero-Shot vs. Two-Stage Pipeline Comparison

| Model | Zero-Shot Macro-F1 | **Two-Stage Pipeline Macro-F1** | Gain ($\Delta$) |
|---|:---:|:---:|:---:|
| Llama-3.1-8B-Instruct | 0.358 | **0.491** | $+0.133$ |
| Gemma-2-9B-it | 0.416 | **0.507** | $+0.091$ |
| **Mistral Small 24B Instruct** | 0.419 | **0.634** | **$+0.215$** |

> **Key Insight**: Structured reasoning acts as a catalyst across all models, but larger parametric capacity (**Mistral 24B**) is essential for storing long-tail factual knowledge (e.g. obscure islands, regional stadiums, historical award recipients).

---

## 6. Prediction Format

Outputs are saved in JSONL format with standard fields:

```json
{"SubjectEntity": "Dominican Republic", "Relation": "countryLandBordersCountry", "ObjectEntities": ["Haiti"]}
{"SubjectEntity": "Mauritius", "Relation": "countryLandBordersCountry", "ObjectEntities": []}
{"SubjectEntity": "Wellington Island", "Relation": "hasArea", "ObjectEntities": ["5556"]}
```

---

## 7. Relation Scope & Definitions

| Relation | Ground-Truth Scope |
|---|---|
| `countryLandBordersCountry` | Countries sharing a **land** border (maritime excluded; island nations $\to \emptyset$) |
| `personHasCityOfDeath` | Specific **city** of death (living persons or unknown cities $\to \emptyset$) |
| `hasCapacity` | Maximum spectator capacity of the venue as an integer (Wikidata P1083) |
| `awardWonBy` | Entities (persons/organizations) that received the specific award |
| `companyTradesAtStockExchange` | Stock exchange(s) where shares are publicly traded (private companies $\to \emptyset$) |
| `hasArea` | Total surface area (land + inland water) in $\text{km}^2$ (Wikidata P2046) |

---