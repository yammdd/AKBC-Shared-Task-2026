import argparse
import sys

import prompts
from language_model import TpuClient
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
    ap = argparse.ArgumentParser(description="Zero-shot baseline predictions for TPU server or HF model.")
    ap.add_argument("-i", "--input", required=True, help="Input JSONL (rows to predict).")
    ap.add_argument("-u", "--url", help="Cloudflare tunnel URL of the TPU server (e.g. https://xxxx.trycloudflare.com).")
    ap.add_argument("-m", "--model", help="Local HF model path or name (if not using -u TPU server).")
    ap.add_argument("-o", "--output", required=True, help="Output predictions JSONL.")
    ap.add_argument("-b", "--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    args = ap.parse_args()

    if not args.url and not args.model:
        ap.error("You must specify either -u TPU_SERVER_URL or -m HF_MODEL_PATH")

    records = read_jsonl(args.input)
    records = [r for r in records if r.get("Relation", "").strip() in prompts.ALL_RELATIONS]
    print(f"Loaded {len(records)} records from {args.input}")

    if args.url:
        lm = TpuClient(api_url=args.url)
        print(f"TPU API Client connected -> {args.url}")
    else:
        from language_model import LanguageModel
        lm = LanguageModel(args.model)
        print(f"Local HuggingFace model loaded -> {args.model}")

    by_relation = {}
    for idx, rec in enumerate(records):
        rel = rec.get("Relation", "").strip()
        subj = rec.get("SubjectEntity", "").strip()
        if rel and subj:
            by_relation.setdefault(rel, []).append((idx, subj))

    results = {}
    for rel in sorted(by_relation):
        items = by_relation[rel]
        template = prompts.ZERO_SHOT_PROMPTS.get(rel)
        if not template:
            for idx, _ in items:
                results[idx] = []
            continue

        texts = [template.format(subject=subj) for _, subj in items]
        raws = lm.generate_batch(
            texts,
            system_text=prompts.ZERO_SHOT_SYSTEM,
            max_new_tokens=args.max_new_tokens,
            temperature=0.0,
            use_chat_template=True,
            batch_size=args.batch_size,
            desc=f"zero-shot {rel}",
        )
        for (idx, _), raw in zip(items, raws):
            parsed = parse_zero_shot(rel, raw)
            results[idx] = deduplicate(clean_parentheses(parsed))

    outputs = []
    for idx, rec in enumerate(records):
        outputs.append({
            "SubjectEntity": rec["SubjectEntity"].strip(),
            "Relation": rec["Relation"].strip(),
            "ObjectEntities": results.get(idx, []),
        })

    write_jsonl(outputs, args.output)
    print(f"Wrote {len(outputs)} zero-shot predictions to {args.output}")


if __name__ == "__main__":
    main()