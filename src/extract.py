import argparse
import gc

import torch
from tqdm import tqdm

import prompts
from language_model import LanguageModel
from data_io import read_jsonl, write_jsonl
from postprocess import (
    find_json_array,
    extract_number,
    clean_string,
    deduplicate,
    parse_final_answer,
    clean_parentheses,
)

MAX_INPUT_TOKENS = 7800


def load_evidence(paths):
    evidence = {}
    for path in paths:
        rows = read_jsonl(path)
        for r in rows:
            evidence[(r["subject"], r["relation"])] = r["evidence"]
        print(f"Loaded {len(rows)} evidence records from {path}")
    return evidence


def extract_record(lm, subject, relation, evidence, max_input_tokens=MAX_INPUT_TOKENS):
    if relation in prompts.COT_RELATIONS:
        values = parse_final_answer(relation, evidence)
        if not values:
            template, max_tok = prompts.EXTRACTOR_PROMPTS[relation]
            user_text = template.format(subject=subject, evidence=evidence)
            raw = lm.generate(
                user_text, system_text=prompts.EXTRACTOR_SYSTEM,
                max_new_tokens=max_tok, temperature=0.0,
                max_input_tokens=max_input_tokens,
            )
            values = clean_string(find_json_array(raw))
            if relation in ("hasArea", "hasCapacity"):
                if values:
                    num = extract_number(values[0])
                    values = [num] if num else []
            elif relation == "personHasCityOfDeath":
                values = values[:1]
                if values and values[0].lower() in ("none", "unknown", "n/a", ""):
                    values = []
        return values

    template, max_tok = prompts.EXTRACTOR_PROMPTS[relation]
    max_chars = prompts.MAX_EVIDENCE_CHARS.get(relation, prompts.DEFAULT_MAX_EVIDENCE_CHARS)
    if len(evidence) > max_chars:
        evidence = evidence[:max_chars] + "\n[...truncated...]"
    user_text = template.format(subject=subject, evidence=evidence)
    raw = lm.generate(
        user_text, system_text=prompts.EXTRACTOR_SYSTEM,
        max_new_tokens=max_tok, temperature=0.0,
        max_input_tokens=max_input_tokens,
    )
    return clean_string(find_json_array(raw))


def main():
    ap = argparse.ArgumentParser(description="Extract predictions from evidence.")
    ap.add_argument("-i", "--input", required=True, help="Input JSONL (rows to predict).")
    ap.add_argument("-m", "--model", required=True, help="Extractor HF model path or name.")
    ap.add_argument("-e", "--evidence", required=True, nargs="+",
                    help="One or more evidence JSONL files.")
    ap.add_argument("-o", "--output", required=True, help="Output predictions JSONL.")
    ap.add_argument("--max-input-tokens", type=int, default=MAX_INPUT_TOKENS,
                    help="Cap on tokenized evidence length. Lower this (e.g. 4096) "
                         "to avoid OOM on memory-tight GPUs.")
    ap.add_argument("--empty-cache-every", type=int, default=1,
                    help="Call torch.cuda.empty_cache() every N records.")
    args = ap.parse_args()

    records = read_jsonl(args.input)
    print(f"Loaded {len(records)} records from {args.input}")
    evidence_dict = load_evidence(args.evidence)

    lm = LanguageModel(args.model)

    outputs = []
    for idx, rec in enumerate(tqdm(records, desc="Extraction")):
        subject = rec["SubjectEntity"].strip()
        relation = rec["Relation"].strip()
        evidence = evidence_dict.get((subject, relation), "")
        if not evidence:
            outputs.append({"SubjectEntity": subject, "Relation": relation, "ObjectEntities": []})
            continue

        values = extract_record(lm, subject, relation, evidence,
                                max_input_tokens=args.max_input_tokens)
        values = deduplicate(values)
        outputs.append({
            "SubjectEntity": subject,
            "Relation": relation,
            "ObjectEntities": values,
        })
        if args.empty_cache_every and (idx + 1) % args.empty_cache_every == 0:
            torch.cuda.empty_cache()

    del lm
    gc.collect()
    torch.cuda.empty_cache()

    for row in outputs:
        row["ObjectEntities"] = clean_parentheses(row["ObjectEntities"])

    write_jsonl(outputs, args.output)
    print(f"Wrote {len(outputs)} predictions to {args.output}")


if __name__ == "__main__":
    main()