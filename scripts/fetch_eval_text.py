"""Standalone TLP 5.0-compliant helper to reconstruct official RFCXML v3 paragraph text for gold_labels.jsonl.

Fetches canonical RFCXML v3 files directly from https://www.rfc-editor.org/rfc/rfc{num}.xml
for the 4 held-out evaluation RFCs (9000, 9110, 9421, 9449), flattens inline XML tags identically
to scripts/01_fetch_rfcxml.py (`"".join(t_elem.itertext())` + whitespace normalization), and joins
paragraph text onto `gold_labels.jsonl` by `(rfc_number, pn)`.

Attribution: Source RFC specifications are Copyright (c) IETF Trust and the persons identified as
the document authors, subject to IETF Trust Legal Provisions (TLP 5.0).
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import requests
from lxml import etree

RFC_URL = "https://www.rfc-editor.org/rfc/rfc{num}.xml"
UA = {"User-Agent": "normspec-rfc-eval-fetcher/1.0 (TLP 5.0 compliant; IETF attribution)"}


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def fetch_rfc_paragraphs(rfc_number: int, cache_dir: Path | None = None) -> dict[str, str]:
    xml_bytes: bytes | None = None
    if cache_dir is not None:
        cached = cache_dir / f"rfc{rfc_number}.xml"
        if cached.exists() and cached.stat().st_size > 0:
            xml_bytes = cached.read_bytes()
    if xml_bytes is None:
        url = RFC_URL.format(num=rfc_number)
        resp = requests.get(url, headers=UA, timeout=90)
        resp.raise_for_status()
        xml_bytes = resp.content
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            (cache_dir / f"rfc{rfc_number}.xml").write_bytes(xml_bytes)
        time.sleep(0.3)

    root = etree.fromstring(xml_bytes, etree.XMLParser(resolve_entities=False, huge_tree=True))
    etree.strip_elements(root, etree.Comment, "cref", with_tail=False)
    pn_to_text: dict[str, str] = {}
    for t in root.iter("t"):
        if any(a.tag in ("artwork", "sourcecode") for a in t.iterancestors()):
            continue
        pn = t.get("pn")
        if pn:
            txt = norm_ws("".join(t.itertext()))
            if txt:
                pn_to_text[pn] = txt
    return pn_to_text


def hydrate_gold_labels(input_jsonl: Path, output_jsonl: Path, cache_dir: Path | None = None) -> int:
    rows: list[dict[str, Any]] = [
        json.loads(line) for line in input_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    rfcs = sorted({int(r["rfc_number"]) for r in rows})
    by_rfc = {n: fetch_rfc_paragraphs(n, cache_dir=cache_dir) for n in rfcs}

    hydrated: list[dict[str, Any]] = []
    for r in rows:
        n = int(r["rfc_number"])
        pn = str(r["pn"])
        if pn not in by_rfc[n]:
            raise KeyError(f"Could not find pn={pn!r} in canonical RFC {n} XML")
        text = by_rfc[n][pn]
        # Verify every gold non-null span is a verbatim substring of reconstructed text
        clauses = json.loads(r["completion"])
        for obj in clauses:
            for field in ("quote", "actor", "condition", "action"):
                val = obj.get(field)
                if val is not None and norm_ws(val) not in text:
                    raise ValueError(f"Span mismatch on ({n}, {pn}) field {field}: {val!r}")
        hydrated.append(
            {
                "rfc_number": n,
                "pn": pn,
                "section_title": r.get("section_title", ""),
                "text": text,
                "bucket": r.get("bucket", ""),
                "split": r.get("split", "eval"),
                "completion": r["completion"],
            }
        )

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    output_jsonl.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in hydrated), encoding="utf-8")
    return len(hydrated)


def main() -> None:
    ap = argparse.ArgumentParser(description="Reconstruct canonical RFCXML v3 text for gold_labels.jsonl")
    ap.add_argument("--input", default="gold_labels.jsonl", help="Input gold_labels.jsonl (metadata + labels)")
    ap.add_argument("--out", default="gold_labels_hydrated.jsonl", help="Output JSONL with reconstructed RFC text")
    ap.add_argument("--cache-dir", default=None, help="Optional directory to cache downloaded RFCXML files")
    args = ap.parse_args()

    cache = Path(args.cache_dir) if args.cache_dir else None
    n = hydrate_gold_labels(Path(args.input), Path(args.out), cache_dir=cache)
    print(f"Successfully reconstructed and span-verified {n} rows -> {args.out}")


if __name__ == "__main__":
    main()
