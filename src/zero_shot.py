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
    clean_parentheses,
)


def parse_zero_shot(relation, raw):
    raw = raw.strip()
    if relation in ("hasArea", "hasCapacity"):
        if raw.startswith("["):
            arr = find_json_array(raw)
            if arr:
                num = extract_number(arr[0])
                return [num] if num else []
            return []
        num = extract_number(raw)
        return [num] if num else []

    if relation == "personHasCityOfDeath":
        if raw.startswith("["):
            values = find_json_array(raw)[:1]
        else:
            clean = raw.strip('"').strip("'").strip()
            values = [clean] if clean else []
        if values and values[0].lower() in ("none", "unknown", "n/a", ""):
            values = []
        return values

    return clean_string(find_json_array(raw))


def main():
    ap = argparse.ArgumentParser(description="Zero-shot baseline predictions.")
    ap.add_argument("-i", "--input", required=True, help="Input JSONL (rows to predict).")
    ap.add_argument("-m", "--model", required=True, help="HF model path or name.")
    ap.add_argument("-o", "--output", required=True, help="Output predictions JSONL.")
    ap.add_argument("-r", "--relations", default="all",
                    help="'all' or a comma-separated list of relations.")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    args = ap.parse_args()

    records = read_jsonl(args.input)
    if args.relations.strip().lower() != "all":
        wanted = {r.strip() for r in args.relations.split(",") if r.strip()}
        records = [r for r in records if r.get("Relation", "").strip() in wanted]
    print(f"Loaded {len(records)} records from {args.input}")

    lm = LanguageModel(args.model)

    outputs = []
    for idx, rec in enumerate(tqdm(records, desc="Zero-shot")):
        subject = rec["SubjectEntity"].strip()
        relation = rec["Relation"].strip()
        template = prompts.ZERO_SHOT_PROMPTS.get(relation)
        if template is None:
            outputs.append({"SubjectEntity": subject, "Relation": relation, "ObjectEntities": []})
            continue

        user_text = template.format(subject=subject)
        raw = lm.generate(
            user_text, system_text=prompts.ZERO_SHOT_SYSTEM,
            max_new_tokens=args.max_new_tokens, temperature=0.0,
        )
        values = deduplicate(parse_zero_shot(relation, raw))
        outputs.append({
            "SubjectEntity": subject,
            "Relation": relation,
            "ObjectEntities": values,
        })
        if (idx + 1) % 50 == 0:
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