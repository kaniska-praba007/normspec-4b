"""Phase 2.3 — deterministic structural + extractive hygiene gate for NormSpec labels.

Usage:
  python scripts/02_verify_labels.py --selftest                      # 10 unit tests
  python scripts/02_verify_labels.py --input X.jsonl --out Y.jsonl   # rows: {rfc_number, pn, text, completion}
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
MODALITIES = (
    "MUST", "MUST NOT", "REQUIRED", "SHALL", "SHALL NOT", "SHOULD", "SHOULD NOT",
    "RECOMMENDED", "NOT RECOMMENDED", "MAY", "OPTIONAL",
)
KEYS = ("quote", "modality", "actor", "condition", "action")
UPPER_KW = re.compile(
    r"\b(MUST NOT|MUST|REQUIRED|SHALL NOT|SHALL|SHOULD NOT|SHOULD|NOT RECOMMENDED|RECOMMENDED|MAY|OPTIONAL)\b"
)
BOILER_RE = re.compile(
    r"(key\s*words.*(BCP\s*14|RFC\s*2119|RFC\s*8174).*interpreted|"
    r"when,\s*and\s*only\s*when,\s*they\s*appear\s*in\s*all\s*capitals)",
    re.I | re.S,
)
FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?```\s*$", re.S | re.I)
START_KW = re.compile(r"^(MUST NOT|MUST|REQUIRED|SHALL NOT|SHALL|SHOULD NOT|SHOULD|NOT RECOMMENDED|RECOMMENDED|MAY|OPTIONAL)\b")


def nw(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


@dataclass
class Result:
    ok: bool
    errors: list[str] = field(default_factory=list)
    repairs: list[str] = field(default_factory=list)   # logged separately from errors
    objects: list[dict[str, Any]] = field(default_factory=list)


def expects_empty(paragraph: str) -> bool:
    """Paragraphs with no uppercase keyword, or BCP 14 boilerplate, must yield []."""
    p = nw(paragraph)
    return not UPPER_KW.search(p) or bool(BOILER_RE.search(p))


def action_follows_modality(quote: str, modality: str, action: str) -> bool:
    """True if some uppercase occurrence of `modality` in quote is immediately followed by `action`."""
    pat = re.compile(r"(?<![A-Za-z])(?<!NOT )" + re.escape(modality) + r"(?![A-Za-z])") if modality == "RECOMMENDED" \
        else re.compile(r"(?<![A-Za-z])" + re.escape(modality) + r"(?![A-Za-z])")
    for m in pat.finditer(quote):
        rest = quote[m.end():].lstrip()
        if rest.startswith(action):
            # single-word modality must not silently swallow a following NOT (MUST NOT etc.)
            return True
    return False


def verify(paragraph: str, raw: str) -> Result:
    res = Result(ok=False)
    para = nw(paragraph)
    text = raw.strip()
    m = FENCE_RE.match(text)
    if m:
        text = m.group(1).strip()
        res.repairs.append("stripped_markdown_fence")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        res.errors.append(f"invalid_json: {e.msg}")
        return res
    if not isinstance(data, list):
        res.errors.append("not_a_json_array")
        return res

    seen: set[str] = set()
    for i, obj in enumerate(data):
        tag = f"obj[{i}]"
        if not isinstance(obj, dict):
            res.errors.append(f"{tag}: not an object")
            continue
        if tuple(obj.keys()) != KEYS and set(obj.keys()) != set(KEYS):
            res.errors.append(f"{tag}: keys {sorted(obj.keys())} != {sorted(KEYS)}")
            continue
        bad_type = [k for k in KEYS if obj[k] is not None and not isinstance(obj[k], str)]
        if bad_type:
            res.errors.append(f"{tag}: non-string fields {bad_type}")
            continue
        quote, modality, actor, cond, action = (obj[k] for k in KEYS)
        if modality not in MODALITIES:
            res.errors.append(f"{tag}: modality {modality!r} not in enum")
            continue
        if not quote or not action or not nw(quote) or not nw(action):
            res.errors.append(f"{tag}: quote/action must be non-null and non-empty")
            continue
        q, a = nw(quote), nw(action)
        if not re.search(r"(?<![A-Za-z])" + re.escape(modality) + r"(?![A-Za-z])", q):
            res.errors.append(f"{tag}: modality {modality!r} not verbatim (uppercase) in quote")
        for name, val in (("quote", q), ("actor", nw(actor) if actor else actor),
                          ("condition", nw(cond) if cond else cond), ("action", a)):
            if val is None:
                continue
            if val == "" or val not in para:
                res.errors.append(f"{tag}: {name} is not an exact substring of the paragraph")
        if actor is not None and not nw(actor):
            res.errors.append(f"{tag}: actor is empty string (use null)")
        if cond is not None and not nw(cond):
            res.errors.append(f"{tag}: condition is empty string (use null)")
        if START_KW.match(a):
            res.errors.append(f"{tag}: action starts with a modality keyword")
        elif modality in ("MUST", "SHALL", "SHOULD") and re.match(r"NOT\b", a):
            res.errors.append(f"{tag}: use two-word modality '{modality} NOT' instead of '{modality}' + action 'NOT ...'")
        elif a not in q:
            res.errors.append(f"{tag}: action is not a substring of quote")
        elif not action_follows_modality(q, modality, a):
            res.errors.append(f"{tag}: action does not start immediately after the modality keyword")
        key = json.dumps({k: (nw(v) if isinstance(v, str) else v) for k, v in obj.items()}, sort_keys=True)
        if key in seen:
            res.repairs.append("deduplicated_identical_object")
            continue
        seen.add(key)
        res.objects.append(obj)

    if expects_empty(paragraph) and data:
        res.errors.append("non-normative paragraph (no uppercase keyword or BCP 14 boilerplate) must output []")
    res.ok = not res.errors
    return res


# ------------------------------------------------------------------ self tests
def _guideline_examples() -> list[tuple[str, str]]:
    txt = (ROOT / "docs" / "ANNOTATION_GUIDELINES.md").read_text(encoding="utf-8")
    out = re.findall(r"Paragraph:\n(.*?)\nOutput:\n(.*?)\n(?:\n|<!--)", txt, re.S)
    assert len(out) == 5, f"expected 5 few-shot examples, found {len(out)}"
    return out


def selftest() -> int:
    P1 = "A server MUST send a SETTINGS frame at the start of a connection."
    good1 = json.dumps([{"quote": "A server MUST send a SETTINGS frame at the start of a connection", "modality": "MUST",
                         "actor": "A server", "condition": None, "action": "send a SETTINGS frame at the start of a connection"}])
    P2 = "If the signature is invalid, the recipient MUST NOT process the message further."
    P3 = "When a request cannot be parsed, an error MUST be returned to the client."
    P4 = "An endpoint MUST validate the token and SHOULD log any failure."
    P5 = "A client may retry the request, and it should wait before doing so."
    base = json.loads(good1)[0]

    def mut(**kw: Any) -> str:
        return json.dumps([{**base, **kw}])

    tests: list[tuple[str, bool]] = []

    def t(name: str, cond: bool) -> None:
        tests.append((name, bool(cond)))

    # 1: the five few-shot examples in the guidelines all pass (and match BLUEPRINT verbatim)
    ex = _guideline_examples()
    t("1 five few-shot examples verify clean", all(verify(p, o).ok for p, o in ex))
    # 2: valid object; MUST NOT two-word preference; MUST vs MUST NOT mismatch rejected
    r = verify(P2, json.dumps([{"quote": "the recipient MUST NOT process the message further", "modality": "MUST",
                                "actor": "the recipient", "condition": None, "action": "NOT process the message further"}]))
    t("2 single-word MUST swallowing NOT rejected", not r.ok)
    # 3: passive voice with actor null passes
    t("3 passive actor null passes", verify(P3, json.dumps([{"quote": "an error MUST be returned to the client", "modality": "MUST",
        "actor": None, "condition": "When a request cannot be parsed", "action": "be returned to the client"}])).ok)
    # 4: compound sentence -> two objects pass; identical duplicate is deduplicated and logged
    two = json.loads(ex[3][1])
    r = verify(P4, json.dumps(two + [two[0]]))
    t("4 compound passes + dedupe logged", r.ok and len(r.objects) == 2 and "deduplicated_identical_object" in r.repairs)
    # 5: lowercase hard negative: [] ok, non-empty rejected
    t("5 lowercase negative: [] ok, non-empty rejected", verify(P5, "[]").ok and not verify(P5, mut(quote="it should wait before doing so", modality="SHOULD")).ok)
    # 6: markdown fence repaired and logged separately
    r = verify(P1, "```json\n" + good1 + "\n```")
    t("6 markdown fence stripped (logged, not an error)", r.ok and r.repairs == ["stripped_markdown_fence"])
    # 7: schema: bad enum / missing key / extra key / non-array / invalid json
    t("7 schema violations rejected", all(not verify(P1, x).ok for x in [
        mut(modality="must"), json.dumps([{k: v for k, v in base.items() if k != "actor"}]),
        json.dumps([{**base, "extra": 1}]), "{}", "not json", ]))
    # 8: hallucinated / paraphrased spans rejected
    t("8 non-substring spans rejected", all(not verify(P1, x).ok for x in [
        mut(actor="The server"), mut(action="transmit a SETTINGS frame"), mut(condition="if connected"),
        mut(quote="A server MUST send SETTINGS")]))
    # 9: action must not start with modality keyword, and must start immediately after the modality
    t("9 action boundary rules enforced", all(not verify(P1, x).ok for x in [
        mut(action="MUST send a SETTINGS frame at the start of a connection"),
        mut(action="a SETTINGS frame at the start of a connection")]))
    # 10: whitespace normalization: newlines/multiple spaces in paragraph OK; no keyword/boilerplate must be []
    P6 = "A server  MUST\n send a SETTINGS frame at the start\nof a connection."
    boiler = ("The key words \"MUST\", \"MUST NOT\" in this document are to be interpreted as described in BCP 14 "
              "[RFC2119] [RFC8174] when, and only when, they appear in all capitals, as shown here.")
    t("10 whitespace normalized; boilerplate must be []", verify(P6, good1).ok and verify(boiler, "[]").ok and not verify(boiler, good1).ok)

    # blueprint must carry the span rules verbatim
    g = (ROOT / "docs" / "ANNOTATION_GUIDELINES.md").read_text(encoding="utf-8")
    b = (ROOT / "docs" / "BLUEPRINT.md").read_text(encoding="utf-8")
    pat = re.compile(r"<!-- BEGIN SPAN RULES -->(.*?)<!-- END SPAN RULES -->", re.S)
    gm, bm = pat.search(g), pat.search(b)
    blueprint_ok = bool(gm and bm and gm.group(1) == bm.group(1))

    passed = sum(ok for _, ok in tests)
    for name, ok in tests:
        print(("PASS " if ok else "FAIL ") + name)
    print(f"{passed}/{len(tests)} unit tests passed")
    print(f"BLUEPRINT.md span rules + 5 examples verbatim-identical to ANNOTATION_GUIDELINES.md: {blueprint_ok}")
    return 0 if passed == len(tests) == 10 and blueprint_ok else 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--input")
    ap.add_argument("--out")
    ap.add_argument("--completion-key", default="completion")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(selftest())
    assert args.input and args.out, "--input and --out required"
    rows = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines() if line.strip()]
    assert rows, "empty input"
    kept, stats = [], {"total": len(rows), "ok": 0, "failed": 0, "repaired_fence": 0, "errors": {}}
    for r in rows:
        v = verify(r["text"], r[args.completion_key])
        if v.ok:
            stats["ok"] += 1
            stats["repaired_fence"] += "stripped_markdown_fence" in v.repairs
            kept.append({**r, "completion_clean": json.dumps(v.objects, ensure_ascii=False, separators=(",", ":"))})
        else:
            stats["failed"] += 1
            for e in v.errors:
                k = re.sub(r"obj\[\d+\]: ", "", e).split(":")[0][:60]
                stats["errors"][k] = stats["errors"].get(k, 0) + 1
    Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
