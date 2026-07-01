# The Weight of Evidence: Two-Stage Knowledge Base Construction from Language Models

System and code for our submission to the **[AKBC / LM-KBC Shared Task 2026](https://lm-kbc.github.io/challenge2026/)** (co-located with EMNLP 2026). The task is to build knowledge-base entries from language models in a **closed-book** setting: given a `(subject, relation)` pair, predict the *complete* set of correct object entities - which may be **empty, single, or many-valued** - using only the model's parametric knowledge (no web search, no retrieval, no fine-tuning), under a **≤ 32B** parameter budget.

---

## 1. Approach at a glance

Our system separates *recalling knowledge* from *formatting the output* with a **two-stage, relation-routed** pipeline:

![pipeline](assets/pipeline.png)

- **Stage 1 - Evidence generation.** The model answers in free form: it lists countries / exchanges, or reasons step-by-step (chain-of-thought) about a number or a city.
- **Stage 2 - Extraction.** A model reads the evidence and emits a strict JSON array of objects.
- **Relation routing.** Each relation is assigned to the model + prompt style that suits its cardinality:

| Group | Model | Relations |
|---|---|---|
| Many-valued (free-text listing) | Gemma-2-9B-it | `awardWonBy`, `countryLandBordersCountry`, `companyTradesAtStockExchange` |
| Single-valued (CoT + confidence gate) | Llama-3.1-8B-Instruct | `hasArea`, `hasCapacity`, `personHasCityOfDeath` |

Total inference footprint: **9B + 8B = 17B ≤ 32B**. All relations decode greedily (temperature 0) except `awardWonBy`, which uses sampling (temperature 0.8) with multiple decade-scoped prompts to boost recall.

A **confidence gate** in the CoT prompts lets the model output `FINAL_ANSWER: []` when unsure - so that an empty prediction becomes a valid, correct answer when the ground truth is genuinely empty (a person still alive, an island with no land border, etc.).

---

## 2. Repository layout

```
akbc-shared-task-2026/
├── assets/
├── data/                     # train / val / test JSONL (organizer-provided)
├── src/
│   ├── prompts.py            # all prompt templates + per-relation config
│   ├── language_model.py     # HF model wrapper
│   ├── data_io.py            # JSONL read/write
│   ├── postprocess.py        # JSON/number parsing, dedup, FINAL_ANSWER parsing
│   ├── generate_evidence.py  # Stage 1 CLI
│   ├── extract.py            # Stage 2 CLI
│   └── zero_shot.py          # single-prompt baseline (for ablations)
├── evaluate.py               # official scorer (macro/micro P, R, F1)
├── requirements.txt
└── README.md
```

---

## 3. Installation

```bash
pip install -r requirements.txt
```

You also need the two open-weight checkpoints (any local path or HF id works):

- `google/gemma-2-9b-it`
- `meta-llama/Llama-3.1-8B-Instruct`

> **Hardware.** Everything runs on **2× NVIDIA T4 (16 GB each)** (Kaggle GPU for free!). Models are sharded automatically via `device_map="auto"` and loaded in `float16`.

---

## 4. Reproducing our results

Run the commands **from inside `src/`** (the modules import each other by relative path). Below, `$GEMMA` and `$LLAMA` are your checkpoint paths.

### Step 1 - Generate evidence

Free-text relations with Gemma:

```bash
python generate_evidence.py \
  --model $GEMMA \
  --input ../data/val.jsonl \
  --relations generative \
  --output ev_gen.jsonl
```

Chain-of-thought relations with Llama:

```bash
python generate_evidence.py \
  --model $LLAMA \
  --input ../data/val.jsonl \
  --relations cot \
  --output ev_cot.jsonl
```

`--relations` accepts `generative`, `cot`, `all`, or a comma-separated list
(e.g. `hasArea,hasCapacity`).

### Step 2 - Extract predictions

```bash
python extract.py \
  --model $GEMMA \
  --input ../data/val.jsonl \
  --evidence ev_gen.jsonl ev_cot.jsonl \
  --output predictions.jsonl
```

`--evidence` takes **multiple files**; they are merged by `(subject, relation)`.

### Step 3 - Evaluate

```bash
python evaluate.py -g data/val.jsonl -p predictions.jsonl
```

That reproduces the routed system (macro-F1 **0.574** on validation).

---

## 5. Ablations & baseline

**Zero-shot baseline** (one direct prompt per relation, no evidence/CoT — used for the ablation table in the paper):

```bash
python zero_shot.py --model $GEMMA --input ../data/val.jsonl --output zs_gemma.jsonl
python zero_shot.py --model $LLAMA --input ../data/val.jsonl --output zs_llama.jsonl
```

**Single-model full pipeline** (run both stages with one model over *all* relations, to justify routing):

```bash
python generate_evidence.py --model $GEMMA --input ../data/val.jsonl --relations all --output ev_gemma_all.jsonl
python extract.py --model $GEMMA --input ../data/val.jsonl --evidence ev_gemma_all.jsonl --output pred_gemma_all.jsonl
```

Validation macro-F1 per configuration (from the paper):

| Configuration | award | company | borders | area | capacity | death | **All** |
|---|---|---|---|---|---|---|---|
| Baseline (Qwen-3.5-9B) | 0.087 | 0.366 | 0.662 | 0.290 | 0.180 | 0.180 | 0.308 |
| Gemma-2-9B zero-shot | 0.016 | 0.656 | 0.943 | 0.230 | 0.150 | 0.290 | 0.412 |
| Llama-3.1-8B zero-shot | 0.026 | 0.550 | 0.668 | 0.280 | 0.080 | 0.300 | 0.349 |
| Gemma-2-9B full pipeline | 0.133 | 0.723 | 0.981 | 0.470 | 0.160 | 0.310 | 0.490 |
| Llama-3.1-8B full pipeline | 0.132 | 0.524 | 0.818 | 0.560 | 0.240 | 0.540 | 0.509 |
| **Gemma + Llama (routing)** | **0.134** | **0.723** | **0.981** | **0.560** | **0.240** | **0.540** | **0.574** |

---

## 6. Prediction file format

JSONL, one object per line with at least these fields:

```json
{"SubjectEntity": "Dominican Republic", "Relation": "countryLandBordersCountry", "ObjectEntities": ["Haiti"]}
{"SubjectEntity": "Mauritius", "Relation": "countryLandBordersCountry", "ObjectEntities": []}
{"SubjectEntity": "Jiaxing Stadium in Jiaxing", "Relation": "hasCapacity", "ObjectEntities": ["35000"]}
```

- `ObjectEntities` is a list of strings; use `[]` for the empty answer set.
- Numeric relations (`hasArea`, `hasCapacity`) are scored within **5% relative tolerance**; string relations are normalized (lowercased, diacritics/punctuation stripped) and matched against ground-truth labels **and their aliases**.

---

## 7. Relation definitions (scoring scope)

| Relation | Ground-truth scope |
|---|---|
| `countryLandBordersCountry` | Countries sharing a **land** border (maritime excluded); island nations → empty |
| `personHasCityOfDeath` | The **city** of death; living / unknown → empty |
| `hasCapacity` | **Maximum** spectator capacity (integer people) |
| `awardWonBy` | Recipients of the exact award; predecessor/successor awards are distinct |
| `companyTradesAtStockExchange` | Exchanges where the company is listed; unlisted subsidiaries → empty |
| `hasArea` | **Total** area (land + inland water), in km² |

---

## 8. Citation