import re
import json
import unicodedata

CLEAN_PARENS_REGEX = re.compile(r"\s*\([^)]+\)")
YEAR_PREFIX_REGEX = re.compile(r"^\d{4}\s*[:\-–]?\s*")
HTML_TAG_REGEX = re.compile(r"<[^>]+>")
WORK_TITLE_SUFFIX_REGEX = re.compile(r"\s*:\s*[\"'].*?[\"']")
FINAL_ANSWER_REGEX = re.compile(r"FINAL_ANSWER\s*:\s*(\[[^\]]*\]|[^\n]+)", re.IGNORECASE)
NULL_WORDS = {"none", "unknown", "n/a", "", "null", "living person"}


def find_json_array(text):
    text = text.strip()
    start = text.find("[")
    if start == -1:
        return []

    depth = 0
    for i in range(start, len(text)):
        if text[i] == "[":
            depth += 1
        elif text[i] == "]":
            depth -= 1
            if depth == 0:
                try:
                    arr = json.loads(text[start:i + 1])
                    if isinstance(arr, list):
                        return [str(x).strip() for x in arr if str(x).strip()]
                except json.JSONDecodeError:
                    pass
                return []

    # No closing bracket: try to repair a truncated array.
    candidate = text[start:].rstrip().rstrip(",")
    for suffix in ("]", '"]'):
        try:
            arr = json.loads(candidate + suffix)
            if isinstance(arr, list):
                return [str(x).strip() for x in arr if str(x).strip()]
        except json.JSONDecodeError:
            continue
    return []


def extract_number(val_str):
    val_str = str(val_str).replace(" ", "").replace(",", "")
    m = re.search(r"\d+(?:\.\d+)?", val_str)
    return m.group() if m else ""


def clean_string(values):
    cleaned = []
    for v in values:
        v = str(v).strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ('"', "'"):
            v = v[1:-1].strip()
        if v:
            cleaned.append(v)
    return cleaned


def deduplicate(values):
    seen = set()
    unique = []
    for v in values:
        key = str(v).lower().strip()
        if key not in seen:
            seen.add(key)
            unique.append(v)
    return unique


def clean_parentheses(values):
    return [CLEAN_PARENS_REGEX.sub("", str(v)).strip() for v in values]


HONORIFIC_PREFIX_REGEX = re.compile(r"^(?:Dr\.|Prof\.|Sir|Dame|Lord|Lady|Saint|St\.|Mr\.|Mrs\.|Ms\.)\s+", re.IGNORECASE)


def clean_year_prefixes(values):
    cleaned = []
    for v in values:
        v_str = HTML_TAG_REGEX.sub("", str(v).strip()).strip()
        v_str = WORK_TITLE_SUFFIX_REGEX.sub("", v_str).strip()
        v_str = YEAR_PREFIX_REGEX.sub("", v_str).strip()
        v_str = HONORIFIC_PREFIX_REGEX.sub("", v_str).strip()
        if v_str and len(v_str) > 1 and not v_str.isdigit():
            cleaned.append(v_str)
    return cleaned


def clean_values(relation, values):
    flat = []
    for v in values:
        if isinstance(v, list):
            flat.extend(v)
        else:
            flat.append(v)
    vals = clean_string(flat)

    if relation in ("hasArea", "hasCapacity"):
        if not vals:
            return []
        num = extract_number(vals[0])
        return [num] if num else []

    if relation == "personHasCityOfDeath":
        out = []
        for v in vals[:1]:
            if v.lower() in NULL_WORDS or v.lower().startswith("step "):
                continue
            out.append(v)
        return clean_parentheses(out)

    if relation == "awardWonBy":
        vals = clean_year_prefixes(vals)

    return deduplicate(clean_parentheses(vals))


def parse_final_answer(relation, raw):
    m = FINAL_ANSWER_REGEX.search(raw)
    if not m:
        return None
    answer_str = m.group(1).strip()

    if relation in ("hasArea", "hasCapacity"):
        if answer_str.startswith("["):
            arr = find_json_array(answer_str)
            candidate = arr[0] if arr else ""
        else:
            candidate = answer_str
        num = extract_number(candidate)
        if not num:
            return None
        return [num]

    if relation == "personHasCityOfDeath":
        if answer_str.startswith("["):
            if re.fullmatch(r"\[\s*\]", answer_str):
                return []
            arr = find_json_array(answer_str)
            return arr[:1] if arr else None
        clean = answer_str.strip('"').strip("'").strip()
        if not clean or clean.lower().startswith("step ") or clean.lower() in NULL_WORDS:
            return []
        return [clean]

    if answer_str.startswith("["):
        return find_json_array(answer_str)
    bullets = [l.strip("- ").strip() for l in raw.splitlines() if l.strip().startswith("-")]
    vals = [b for b in bullets if b and b.upper() != "NONE"]
    return vals if vals else None