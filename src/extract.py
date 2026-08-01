import argparse

import prompts
from language_model import TpuClient
from data_io import read_jsonl, write_jsonl
from postprocess import parse_final_answer, clean_values, find_json_array


def load_evidence(paths):
    evidence = {}
    for path in paths:
        rows = read_jsonl(path)
        for r in rows:
            evidence[(r["subject"], r["relation"])] = r["evidence"]
        print(f"Loaded {len(rows)} evidence records from {path}")
    return evidence


def truncate_evidence(relation, text):
    max_chars = prompts.MAX_EVIDENCE_CHARS.get(relation, prompts.DEFAULT_MAX_EVIDENCE_CHARS)
    if len(text) > max_chars:
        return text[:max_chars] + "\n[...truncated...]"
    return text


def main():
    ap = argparse.ArgumentParser(description="Extract final predictions from evidence (batched).")
    ap.add_argument("-i", "--input", required=True, help="Input JSONL (rows to predict).")
    ap.add_argument("-u", "--url", required=True,
                    help="Cloudflare tunnel URL of the TPU server "
                         "(e.g. https://xxxx.trycloudflare.com).")
    ap.add_argument("-e", "--evidence", required=True, nargs="+",
                    help="One or more evidence JSONL files (merged; later files win).")
    ap.add_argument("-o", "--output", required=True, help="Output predictions JSONL.")
    ap.add_argument("-b", "--batch-size", type=int, default=16)
    args = ap.parse_args()

    records = read_jsonl(args.input)
    print(f"Loaded {len(records)} records from {args.input}")
    evidence_dict = load_evidence(args.evidence)

    results = {}      # idx -> final ObjectEntities
    queue = []        # (idx, subject, relation, evidence) needing LLM extraction
    missing = 0

    for idx, rec in enumerate(records):
        subject = rec["SubjectEntity"].strip()
        relation = rec["Relation"].strip()
        ev = evidence_dict.get((subject, relation), "")

        if not ev:
            results[idx] = []
            missing += 1
            continue

        if relation in prompts.COT_RELATIONS:
            parsed = parse_final_answer(relation, ev)
            if parsed is None:
                queue.append((idx, subject, relation, ev))
            else:
                results[idx] = clean_values(relation, parsed)
        else:
            queue.append((idx, subject, relation, ev))

    if missing:
        print(f"[warn] {missing} records had no evidence -> empty predictions")
    print(f"Direct-parsed {len(results) - missing + missing}/{len(records)} "
          f"({len(queue)} need LLM extraction)")

    lm = TpuClient(api_url=args.url) if queue else None

    # Batched extraction, grouped per relation so max_tokens/stop are uniform.
    for rel in sorted({q[2] for q in queue}):
        items = [q for q in queue if q[2] == rel]
        template, max_tok = prompts.EXTRACTOR_PROMPTS[rel]
        texts = [
            template.format(subject=subj, evidence=truncate_evidence(rel, ev))
            for _, subj, _, ev in items
        ]
        raws = lm.generate_batch(
            texts,
            system_text=prompts.EXTRACTOR_SYSTEM,
            max_new_tokens=max_tok,
            temperature=0.0,
            use_chat_template=True,
            batch_size=args.batch_size,
            desc=f"extract {rel}",
        )
        for (idx, _, _, _), raw in zip(items, raws):
            results[idx] = clean_values(rel, find_json_array(raw))

    outputs = []
    for idx, rec in enumerate(records):
        outputs.append({
            "SubjectEntity": rec["SubjectEntity"].strip(),
            "Relation": rec["Relation"].strip(),
            "ObjectEntities": results.get(idx, []),
        })

    write_jsonl(outputs, args.output)
    print(f"Wrote {len(outputs)} final predictions to {args.output}")


if __name__ == "__main__":
    main()