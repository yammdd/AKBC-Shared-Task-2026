import argparse
import gc

import torch
from tqdm import tqdm

import prompts
from language_model import LanguageModel
from data_io import read_jsonl, write_jsonl
from postprocess import has_answer_marker


def _gen_award(lm, subject, top_p):
    evidence = lm.generate(
        prompts.AWARD_MAIN.format(subject=subject),
        max_new_tokens=2048, temperature=0.8, top_p=top_p,
    )
    for dp in prompts.AWARD_DECADE_PROMPTS:
        more = lm.generate(
            dp.format(subject=subject),
            max_new_tokens=1024, temperature=0.8, top_p=top_p,
        )
        if more.strip() and len(more.strip()) > 10:
            evidence = evidence + "\n\n" + more
    return evidence


def _gen_marker(lm, subject, relation):
    template, max_tok = prompts.MARKER_PROMPTS[relation]
    evidence = lm.generate(
        template.format(subject=subject), max_new_tokens=max_tok, temperature=0.0
    )
    if not has_answer_marker(evidence, relation):
        fb = prompts.FALLBACK[relation].format(subject=subject)
        evidence2 = lm.generate(fb, max_new_tokens=max_tok, temperature=0.0)
        evidence = evidence + "\n\n--- RETRY ---\n" + evidence2
    return evidence


def _gen_cot(lm, subject, relation):
    sys_prompt = prompts.COT_SYSTEMS[relation]
    user_prompt = prompts.USER_TEMPLATES[relation].format(subject=subject)
    max_tok = prompts.COT_MAX_TOKENS[relation]
    return lm.generate(
        user_prompt, system_text=sys_prompt, max_new_tokens=max_tok, temperature=0.0
    )


def generate_evidence(lm, subject, relation, top_p):
    if relation == "awardWonBy":
        return _gen_award(lm, subject, top_p)
    if relation in prompts.MARKER_PROMPTS:
        return _gen_marker(lm, subject, relation)
    if relation in prompts.COT_RELATIONS:
        return _gen_cot(lm, subject, relation)
    raise ValueError(f"Unknown relation: {relation}")


def resolve_relations(spec):
    spec = spec.strip().lower()
    if spec == "generative":
        return set(prompts.GENERATIVE_RELATIONS)
    if spec == "cot":
        return set(prompts.COT_RELATIONS)
    if spec == "all":
        return set(prompts.GENERATIVE_RELATIONS) | set(prompts.COT_RELATIONS)
    return {r.strip() for r in spec.split(",") if r.strip()}


def main():
    ap = argparse.ArgumentParser(description="Generate evidence text from an LM.")
    ap.add_argument("-i", "--input", required=True, help="Input JSONL (subjects/relations).")
    ap.add_argument("-m", "--model", required=True, help="HF model path or name.")
    ap.add_argument("-o", "--output", required=True, help="Output evidence JSONL.")
    ap.add_argument("-r", "--relations", default="all",
                    help="'generative', 'cot', 'all', or a comma-separated list.")
    ap.add_argument("--top-p", type=float, default=0.95)
    args = ap.parse_args()

    wanted = resolve_relations(args.relations)
    records = read_jsonl(args.input)
    records = [r for r in records if r.get("Relation", "").strip() in wanted]
    print(f"Processing {len(records)} records for relations: {sorted(wanted)}")

    lm = LanguageModel(args.model)

    results = []
    for idx, rec in enumerate(tqdm(records, desc="Evidence generation")):
        subject = rec.get("SubjectEntity", "").strip()
        relation = rec.get("Relation", "").strip()
        if not subject or not relation:
            continue
        evidence = generate_evidence(lm, subject, relation, args.top_p)
        results.append({"subject": subject, "relation": relation, "evidence": evidence})
        if (idx + 1) % 50 == 0:
            torch.cuda.empty_cache()

    write_jsonl(results, args.output)
    print(f"Wrote {len(results)} evidence records to {args.output}")

    del lm
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()