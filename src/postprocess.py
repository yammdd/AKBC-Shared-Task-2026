import re
import json

from prompts import ANSWER_MARKERS

CLEAN_REGEX = re.compile(r"\s*\([^)]+\)")


def has_answer_marker(evidence, relation):
    return bool(re.search(ANSWER_MARKERS.get(relation, r"."), evidence, re.MULTILINE))


def find_json_array(text):
    text = text.strip()
    if text.startswith("["):
        try:
            arr = json.loads(text)
            if isinstance(arr, list):
                return [str(x).strip() for x in arr if str(x).strip()]
        except json.JSONDecodeError:
            pass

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
    return []


def extract_number(val_str):
    val_str = val_str.replace(" ", "").replace(",", "")
    m = re.search(r"\d+(?:\.\d+)?", val_str)
    if m:
        return m.group()
    return ""


def clean_string(values):
    cleaned = []
    for v in values:
        v = str(v).strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ('"', "'"):
            v = v[1:-1].strip()
        if v and len(v) > 0:
            cleaned.append(v)
    return cleaned


def deduplicate(values):
    seen = set()
    unique = []
    for v in values:
        key = v.lower().strip()
        if key not in seen:
            seen.add(key)
            unique.append(v)
    return unique


def parse_final_answer(relation, raw):
    fa_match = re.search(r"FINAL_ANSWER\s*:\s*(.+)", raw, re.IGNORECASE)
    if fa_match:
        answer_str = fa_match.group(1).strip()
    else:
        lines = [l.strip() for l in raw.splitlines() if l.strip()]
        answer_str = lines[-1] if lines else ""

    if relation in ("hasArea", "hasCapacity"):
        if answer_str.startswith("["):
            arr = find_json_array(answer_str)
            if arr:
                num = extract_number(arr[0])
                return [num] if num else []
            return []
        num = extract_number(answer_str)
        return [num] if num else []

    elif relation == "personHasCityOfDeath":
        if answer_str.startswith("["):
            arr = find_json_array(answer_str)
            return arr[:1]
        clean = answer_str.strip('"').strip("'").strip()
        if not clean or clean.lower() in ("unknown", "n/a", "none", ""):
            return []
        return [clean]
    return []


def clean_parentheses(values):
    return [CLEAN_REGEX.sub("", obj).strip() for obj in values]