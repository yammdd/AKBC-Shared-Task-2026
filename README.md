# REAP: Relation-Aware Elicitation and Parsing for Closed-Book Knowledge Base Construction from LLMs

Official repository for our submission to the **[AKBC / LM-KBC Shared Task 2026](https://lm-kbc.github.io/challenge2026/)** (co-located with EMNLP 2026).

This task evaluates **closed-book knowledge base construction (KBC)**: given a `(subject, relation)` pair, the system must predict the *complete* set of object entities - which may be **empty ($\emptyset$), single (1), or many-valued ($N$)** - using strictly the model's parametric knowledge (**no RAG, no web search, no external data, no model fine-tuning**) under a **$\le 32$ B parameter budget**.

---

## 1. System Architecture at a Glance

Our system **REAP**, **R**elation-aware **E**licitation **A**nd **P**arsing, operates a unified **Two-Stage Pipeline** powered by a single instruction-tuned model (**Mistral Small 24B Instruct**), executed at high throughput on **Kaggle Google Cloud TPU v5e-8** via a lightweight **vLLM API Server**.

![pipeline](assets/new-pipeline.png)

### Key Methodological Components:
1. **Stage 1 - Relation-Aware Evidence Generation**:
   - **Chronological Multi-Pass Retrieval (`awardWonBy`)**: 1 main pass + 5 decade-scoped queries ($T=0.7$) to maximize recall for large recipient lists.
   - **360-Degree Geographic Sweep (`countryLandBordersCountry`)**: Geographical persona inspecting North, South, East, and West to catch exclaves and small neighboring states.
   - **Step-by-Step CoT + Confidence (Abstention) Gate (`hasArea`, `hasCapacity`, `personHasCityOfDeath`, `companyTradesAtStockExchange`)**: Structured reasoning steps ending with an explicit `FINAL_ANSWER: [...]` or `FINAL_ANSWER: []` (when entities are living, unlisted, or without land borders).

2. **Stage 2 - Direct-Parsing & LLM Extraction**:
   - **Direct-Parsing**: approximately 80% of the records are parsed directly from the `FINAL_ANSWER: [...]` lines using regex algorithms, **substantially reducing the overall computational cost.**.
   - **Fallback LLM Extractor**: Only unparsed or complex evidence (e.g. `awardWonBy` multi-pass evidence) is passed to Stage 2 LLM extraction.

3. **100% Clean Postprocessing (Zero Data Leakage)**:
   - Rule-based normalization: honorific prefix removal (*Dr.*, *Prof.*, *Sir*), bracketed annotation stripping, float/int regex extraction, and case-insensitive deduplication.

---

## 2. Repository Structure

```
AKBC-SHARED-TASK-2026/
├── assets/
├── data/                             # train / val / test JSONL files
├── results/                          # Model outputs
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

Run the zero-shot baseline on the test set:

```bash
python zero_shot.py \
   -u https://xxxxxx.trycloudflare.com \
   -i ../data/test.jsonl \
   -o zero_shot.jsonl \
   -b 32
```

### Step 1 - Stage 1: Generate Evidence & CoT Reasoning

Run evidence generation across all 6 relations via batched TPU inference (`-b 32`):

```bash
python generate_evidence.py \
  -u https://xxxxxx.trycloudflare.com \
  -i ../data/test.jsonl \
  -o evidence_test.jsonl \
  -b 32
```

### Step 2 - Stage 2: Direct-Parsing & LLM Extraction

Extract predictions from generated evidence (automatically applying Direct-Parsing for $\approx 80\%$ of records):

```bash
python extract.py \
  -u https://xxxxxx.trycloudflare.com \
  -i ../data/test.jsonl \
  -e evidence_test.jsonl \
  -o predictions_test.jsonl \
  -b 32
```

### Step 3 - Official Evaluation

Evaluate predictions using the official evaluation script:

```bash
python ../evaluate.py -g ../data/test.jsonl -p predictions_test.jsonl
```

---

## 5. Experimental Results & Scorecard

### Zero-Shot vs. Two-Stage Pipeline Comparison (Validation Set)

| Model | Zero-Shot Macro-F1 | **Two-Stage Pipeline Macro-F1** | Gain ($\Delta$) |
|---|:---:|:---:|:---:|
| Qwen3.5-9B | 0.389 | **0.451** | $+0.062$ |
| Llama-3.1-8B-Instruct | 0.376 | **0.482** | $+0.106$ |
| Gemma-2-9B-it | 0.420 | **0.508** | $+0.088$ |
| **Mistral Small 24B Instruct** | 0.432 | **0.645** | **$+0.213$** |

> **Key Insight**: Structured reasoning acts as a catalyst across all models, but larger parametric capacity (**Mistral 24B**) is essential for storing long-tail factual knowledge (e.g. obscure islands, regional stadiums, historical award recipients).

### Main Two-Stage Pipeline Comparison (Test Set)

| Relation | Baseline (Qwen3.5-9B) | Llama-3.1-8B | Gemma-2-9B-it | **Mistral-24B (Ours)** |
|---|:---:|:---:|:---:|:---:|
| `awardWonBy` | 0.151 | 0.318 | 0.268 | **0.369** |
| `companyTrades` | 0.273 | 0.591 | 0.629 | **0.734** |
| `countryBorders` | 0.732 | 0.790 | 0.914 | **0.946** |
| `hasArea` | 0.340 | 0.480 | 0.490 | **0.770** |
| `hasCapacity` | 0.122 | 0.184 | 0.143 | **0.235** |
| `cityOfDeath` | 0.170 | 0.480 | 0.400 | **0.530** |
| **Overall Macro-F1** | **0.296** | **0.482** | **0.484** | **0.618** |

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

## 8. License

This project is licensed under the **Apache License 2.0** - see the [LICENSE](LICENSE) file for details.

---

## 9. Citation

If you use this code, please cite our paper:

```bibtex
@inproceedings{reap2026,
  title     = {{REAP}: Relation-Aware Elicitation and Parsing for Closed-Book Knowledge Base Construction from {LLM}s},
  author    = {Bui, Thanh-Dan and Do, Thanh-Trung and Nguyen, Tuan-Phong},
  booktitle = {Proceedings of the 10th Workshop on Automated Knowledge Base Construction (AKBC) at EMNLP 2026},
  year      = {2026},
  publisher = {Association for Computational Linguistics}
}
```

Please also cite the AKBC 2026 shared task:

```bibtex
@inproceedings{kalo-etal-2026-akbc-shared-task,
  author    = {Kalo, Jan-Christoph and Nguyen, Tuan-Phong and Razniewski, Simon and Zhang, Bohui},
  title     = {{AKBC Shared Task 2026}: Predicting Complete Knowledge Base Entries from Language Models},
  booktitle = {Proceedings of the 10th Workshop on Automated Knowledge Base Construction (AKBC) at EMNLP 2026},
  year      = {2026},
  publisher = {Association for Computational Linguistics},
  url       = {https://lm-kbc.github.io/challenge2026/}
}
```