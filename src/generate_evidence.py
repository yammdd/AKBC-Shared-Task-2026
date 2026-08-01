import argparse
import re

import prompts
from language_model import TpuClient
from data_io import read_jsonl, write_jsonl


def gen_award(lm, subjects, batch_size):
    evidence = {s: "" for s in subjects}
    passes = [(prompts.AWARD_MAIN, prompts.AWARD_MAIN_MAX_TOKENS)]
    passes += [(p, prompts.AWARD_DECADE_MAX_TOKENS) for p in prompts.AWARD_DECADE_PROMPTS]

    for n, (template, max_tok) in enumerate(passes, 1):
        outs = lm.generate_batch(
            [template.format(subject=s) for s in subjects],
            max_new_tokens=max_tok,
            temperature=prompts.AWARD_TEMPERATURE,
            use_chat_template=True,
            batch_size=batch_size,
            desc=f"awardWonBy pass {n}/{len(passes)}",
        )
        for s, out in zip(subjects, outs):
            if len(out.strip()) > 10:
                evidence[s] = (evidence[s] + "\n\n" + out).strip()

    return [{"subject": s, "relation": "awardWonBy", "evidence": evidence[s]}
            for s in subjects]


def gen_marker(lm, relation, subjects, batch_size):
    template, max_tok = prompts.MARKER_PROMPTS[relation]
    outs = lm.generate_batch(
        [template.format(subject=s) for s in subjects],
        max_new_tokens=max_tok,
        temperature=0.0,
        use_chat_template=True,
        batch_size=batch_size,
        desc=f"{relation}",
    )

    marker = prompts.ANSWER_MARKERS.get(relation, r"BORDERS:")
    retry_idx = [i for i, o in enumerate(outs)
                 if not (re.search(marker, o, re.MULTILINE) or len(o.strip()) >= 8)]
    if retry_idx:
        print(f"  {relation}: retrying {len(retry_idx)} records without marker")
        fb_outs = lm.generate_batch(
            [prompts.FALLBACK[relation].format(subject=subjects[i]) for i in retry_idx],
            max_new_tokens=max_tok,
            temperature=0.0,
            use_chat_template=True,
            batch_size=batch_size,
            desc=f"{relation} retry",
        )
        for j, i in enumerate(retry_idx):
            outs[i] = outs[i] + "\n\n--- RETRY ---\n" + fb_outs[j]

    return [{"subject": s, "relation": relation, "evidence": o}
            for s, o in zip(subjects, outs)]


def _gen_cot_pass(lm, relation, texts, batch_size, temperature, seed, desc):
    max_tok = prompts.COT_MAX_TOKENS[relation]

    outs = lm.generate_batch(
        texts,
        max_new_tokens=max_tok,
        temperature=temperature,
        use_chat_template=True,
        batch_size=batch_size,
        seed=seed,
        desc=desc,
    )

    evidence = [o.strip() for o in outs]
    retry_idx = [i for i, e in enumerate(evidence) if "FINAL_ANSWER" not in e.upper()]
    if retry_idx:
        print(f"  {desc}: retrying {len(retry_idx)} degenerate generations")
        r_outs = lm.generate_batch(
            [texts[i] for i in retry_idx],
            max_new_tokens=max_tok,
            temperature=max(temperature, 0.3),
            use_chat_template=True,
            batch_size=batch_size,
            seed=(seed or 0) + 1000,
            desc=f"{desc} retry",
        )
        for j, i in enumerate(retry_idx):
            if "FINAL_ANSWER" in r_outs[j].upper():
                evidence[i] = r_outs[j].strip()
    return evidence


def gen_cot(lm, relation, subjects, batch_size, samples=1, sample_temp=0.7, seed=42):
    template = prompts.COT_PROMPTS[relation]
    texts = [template.format(subject=s) for s in subjects]

    rows = []
    for k in range(samples):
        temperature = 0.0 if k == 0 else sample_temp
        pass_seed = None if k == 0 else seed + k
        evidence = _gen_cot_pass(
            lm, relation, texts, batch_size, temperature, pass_seed,
            desc=f"{relation} s{k}" if samples > 1 else relation,
        )
        rows.extend(
            {"subject": s, "relation": relation, "evidence": e, "sample": k}
            for s, e in zip(subjects, evidence)
        )
    return rows


def main():
    ap = argparse.ArgumentParser(description="Generate evidence via the TPU vLLM API (batched).")
    ap.add_argument("-i", "--input", required=True, help="Input JSONL (subjects/relations).")
    ap.add_argument("-u", "--url", required=True,
                    help="Cloudflare tunnel URL of the TPU server "
                         "(e.g. https://xxxx.trycloudflare.com).")
    ap.add_argument("-o", "--output", required=True, help="Output evidence JSONL.")
    ap.add_argument("-b", "--batch-size", type=int, default=16)
    args = ap.parse_args()

    records = read_jsonl(args.input)
    by_relation = {}
    for r in records:
        rel = r.get("Relation", "").strip()
        subj = r.get("SubjectEntity", "").strip()
        if rel in prompts.ALL_RELATIONS and subj:
            by_relation.setdefault(rel, []).append(subj)

    total = sum(len(v) for v in by_relation.values())
    print(f"Processing {total} records for relations: {sorted(by_relation)}")

    lm = TpuClient(api_url=args.url)

    if lm.server_model:
        print(f"[info] Server model: '{lm.server_model}'")

    results = []
    for rel in sorted(by_relation):
        subjects = by_relation[rel]
        if rel == "awardWonBy":
            results.extend(gen_award(lm, subjects, args.batch_size))
        elif rel in prompts.MARKER_PROMPTS:
            results.extend(gen_marker(lm, rel, subjects, args.batch_size))
        else:
            results.extend(gen_cot(lm, rel, subjects, args.batch_size))

    write_jsonl(results, args.output)
    print(f"Wrote {len(results)} evidence records to {args.output}")


if __name__ == "__main__":
    main()