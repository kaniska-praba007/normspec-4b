"""Phase 1 â€” Canonical RFCXML v3 corpus, family-disjoint splits, 8-gram/Jaccard decontamination.

Zero Adaption calls. Network: rfc-editor.org only.
Outputs:
  data/processed/train_unlabeled.jsonl
  eval/eval_unlabeled.jsonl
  eval/boilerplate_sanity.jsonl
  data/processed/decontamination_report.json
  data/processed/corpus_stats.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import requests
from lxml import etree

SEED = 42
TRAIN_SHARE_CAP = 0.190       # train paragraph share per RFC (safety margin under 20%)
TRAIN_CHAR_CAP = 0.195        # train character share per RFC (strictly < 20%, long normative paras need headroom)
TRAIN_MAX_CHARS = 600        # train paragraphs longer than this are not sampled (keeps char share under TLP cap)
MIN_TRAIN_ROWS = 1550
TOPIC_BLOCK = re.compile(r"HTTP|QUIC|OAuth|Message Signatures|Grant Negotiation|Authorization for Constrained|Hypertext", re.I)
TRAIN_BLOCK_RFCS = {9113, 9114}  # HTTP/2, HTTP/3 (same family as eval HTTP RFCs 9110/9421)
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw_xml"
PROC = ROOT / "data" / "processed"
EVAL = ROOT / "eval"
INDEX_URL = "https://www.rfc-editor.org/rfc-index.xml"
RFC_URL = "https://www.rfc-editor.org/rfc/rfc{num}.xml"
NS = {"i": "https://www.rfc-editor.org/rfc-index"}  # index namespace is https:// as of 2026
UA = {"User-Agent": "normspec-4b-research/0.1 (hackathon; contact via repo)"}

STD_TRACK = {"PROPOSED STANDARD", "DRAFT STANDARD", "INTERNET STANDARD"}
RFC8174_PHRASE = "when, and only when, they appear in all capitals"
DEFAULT_EVAL = [9110, 9000, 9449, 9421]

N_TRAIN_RFC, N_EVAL_RFC = 16, 4
TRAIN_TARGET = 1700          # spec: ~1,600-1,800
TRAIN_NORM_FRAC = 0.70
EVAL_NORM, EVAL_NEG = 75, 45  # 120 total
NEG_TRAP_FRAC = 0.60          # share of hard negatives that are lowercase traps
MAX_BOILER_SANITY = 8
MIN_BOILER_SANITY = 4
SHARE_LIMIT = 0.20            # strictly below
MIN_CHARS = 60                # minimum paragraph length for sampling

UPPER_KW = re.compile(
    r"\b(MUST NOT|MUST|REQUIRED|SHALL NOT|SHALL|SHOULD NOT|SHOULD|NOT RECOMMENDED|RECOMMENDED|MAY|OPTIONAL)\b"
)
LOWER_KW = re.compile(r"\b(must|shall|should|may|required|recommended|optional)\b")
BOILER_RE = re.compile(
    r"(key\s*words.*(BCP\s*14|RFC\s*2119|RFC\s*8174).*interpreted|"
    r"when,\s*and\s*only\s*when,\s*they\s*appear\s*in\s*all\s*capitals|"
    r"interpreted\s+as\s+described\s+in\s+(BCP\s*14|RFC\s*2119))",
    re.I | re.S,
)
COND_RE = re.compile(r"\b(if|when|unless|whenever|only if|in the event|in case|provided that|once|until|after|before)\b", re.I)
PASSIVE_RE = re.compile(r"\b(be|been|being|is|are|was|were)\s+\w+(ed|en)\b", re.I)


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


# ---------------------------------------------------------------- index / families
def http_get(url: str, dest: Path, refresh: bool = False) -> bytes:
    if dest.exists() and not refresh and dest.stat().st_size > 0:
        return dest.read_bytes()
    r = requests.get(url, headers=UA, timeout=90)
    if r.status_code != 200:
        raise RuntimeError(f"GET {url} -> HTTP {r.status_code}")
    if not r.content:
        raise RuntimeError(f"GET {url} returned empty body")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(r.content)
    time.sleep(0.5)
    return r.content


def rfc_num(doc_id: str) -> int | None:
    m = re.fullmatch(r"RFC(\d+)", doc_id.strip())
    return int(m.group(1)) if m else None


def load_index(refresh: bool) -> tuple[dict[int, dict[str, Any]], dict[int, set[int]]]:
    data = http_get(INDEX_URL, RAW / "rfc-index.xml", refresh)
    root = etree.fromstring(data)
    entries: dict[int, dict[str, Any]] = {}
    adj: dict[int, set[int]] = defaultdict(set)

    def ids(e: etree._Element, tag: str) -> list[int]:
        out: list[int] = []
        for c in e.findall(f"i:{tag}", NS):
            for d in c.findall("i:doc-id", NS):
                n = rfc_num(d.text or "")
                if n is not None:
                    out.append(n)
        return out

    for e in root.findall("i:rfc-entry", NS):
        n = rfc_num(e.findtext("i:doc-id", default="", namespaces=NS))
        if n is None:
            continue
        pc = e.findtext("i:page-count", default="0", namespaces=NS)
        entries[n] = {
            "rfc_number": n,
            "title": norm_ws(e.findtext("i:title", default="", namespaces=NS)),
            "status": e.findtext("i:current-status", default="", namespaces=NS),
            "stream": e.findtext("i:stream", default="", namespaces=NS),
            "pages": int(pc) if pc.isdigit() else 0,
            "obsoleted_by": ids(e, "obsoleted-by"),
            "obsoletes": ids(e, "obsoletes"),
            "updates": ids(e, "updates"),
            "updated_by": ids(e, "updated-by"),
        }
        for key in ("obsoletes", "obsoleted_by", "updates", "updated_by"):
            for m in entries[n][key]:
                adj[n].add(m)
                adj[m].add(n)
    assert len(entries) > 8000, f"rfc-index parse suspicious: {len(entries)} entries"
    return entries, adj


def components(adj: dict[int, set[int]]) -> dict[int, int]:
    comp: dict[int, int] = {}
    for start in sorted(adj):
        if start in comp:
            continue
        stack = [start]
        comp[start] = start
        while stack:
            x = stack.pop()
            for y in adj[x]:
                if y not in comp:
                    comp[y] = start
                    stack.append(y)
    return comp


# ---------------------------------------------------------------- RFCXML parsing
def parse_rfc(num: int, refresh: bool) -> dict[str, Any]:
    data = http_get(RFC_URL.format(num=num), RAW / f"rfc{num}.xml", refresh)
    root = etree.fromstring(data, etree.XMLParser(resolve_entities=False, huge_tree=True))
    assert root.tag == "rfc", f"RFC {num}: root is <{root.tag}>"
    assert root.get("version") == "3" or root.find(".//{*}section") is not None
    etree.strip_elements(root, etree.Comment, "cref", with_tail=False)
    # 8174 check on FULL document before any stripping
    full_text = norm_ws("".join(root.itertext()))
    has_8174 = RFC8174_PHRASE in full_text
    # skip areas
    for bad in root.xpath("//boilerplate | //abstract | //back | //artwork | //sourcecode"):
        pass  # handled by ancestor check below (so nothing is mutated before the 8174 check)
    middle = root.find("middle")
    assert middle is not None, f"RFC {num}: no <middle>"
    paras: list[dict[str, Any]] = []
    missing_pn = 0
    for t in middle.iter("t"):
        if any(a.tag in ("artwork", "sourcecode", "boilerplate", "abstract", "back") for a in t.iterancestors()):
            continue
        pn = t.get("pn")
        if not pn:
            missing_pn += 1
            continue
        text = norm_ws("".join(t.itertext()))
        if not text:
            continue
        title = ""
        for a in t.iterancestors("section"):
            nm = a.find("name")
            if nm is not None:
                title = norm_ws("".join(nm.itertext()))
                break
        paras.append({"rfc_number": num, "pn": pn, "section_title": title, "text": text})
    assert paras, f"RFC {num}: zero paragraphs extracted"
    assert len({p["pn"] for p in paras}) == len(paras), f"RFC {num}: duplicate pn"
    for p in paras:
        p["bucket"] = bucket_of(p["text"])
    return {"rfc_number": num, "has_8174": has_8174, "paras": paras, "missing_pn": missing_pn}


def bucket_of(text: str) -> str:
    if BOILER_RE.search(text):
        return "bcp14_boilerplate"
    if UPPER_KW.search(text):
        return "normative_candidate"
    if LOWER_KW.search(text):
        return "lowercase_trap"
    return "other_non_normative"


def train_cap(n_total: int) -> int:
    return math.floor(TRAIN_SHARE_CAP * n_total)


def cap_for(n_total: int) -> int:
    """Largest sample size strictly < 20% of n_total."""
    return math.ceil(SHARE_LIMIT * n_total) - 1


# ---------------------------------------------------------------- sampling
def features(text: str) -> set[str]:
    f = set()
    if COND_RE.search(text):
        f.add("conditional")
    if PASSIVE_RE.search(text):
        f.add("passive")
    if len(UPPER_KW.findall(text)) > 1 or ";" in text or re.search(r"\b(and|or)\b.*\b(MUST|SHOULD|MAY|SHALL)", text):
        f.add("compound")
    return f


def stratified_norm(pool: list[dict[str, Any]], k: int, rng: random.Random, strat: bool) -> list[dict[str, Any]]:
    pool = pool[:]
    rng.shuffle(pool)
    if not strat:
        return pool[:k]
    groups: dict[str, list[dict[str, Any]]] = {"conditional": [], "passive": [], "compound": [], "plain": []}
    for p in pool:
        fs = features(p["text"])
        key = rng.choice(sorted(fs)) if fs else "plain"
        groups[key].append(p)
    picked: list[dict[str, Any]] = []
    order = ["conditional", "passive", "compound", "plain"]
    while len(picked) < k and any(groups.values()):
        for g in order:
            if groups[g] and len(picked) < k:
                picked.append(groups[g].pop())
    return picked


def sample_rfc(paras: list[dict[str, Any]], n_norm: int, n_neg: int, rng: random.Random, strat: bool, max_chars: int = 10**9) -> list[dict[str, Any]]:
    ok = [p for p in paras if MIN_CHARS <= len(p["text"]) <= max_chars]
    norm = [p for p in ok if p["bucket"] == "normative_candidate"]
    trap = [p for p in ok if p["bucket"] == "lowercase_trap"]
    other = [p for p in ok if p["bucket"] == "other_non_normative"]
    n_trap = min(len(trap), round(n_neg * NEG_TRAP_FRAC))
    n_other = min(len(other), n_neg - n_trap)
    n_trap = min(len(trap), n_neg - n_other)  # backfill
    got_neg = n_trap + n_other
    out = stratified_norm(norm, n_norm, rng, strat)
    rng.shuffle(trap)
    rng.shuffle(other)
    out += trap[:n_trap] + other[:n_other]
    assert len(out) == n_norm + got_neg
    return out


def avail(paras: list[dict[str, Any]], max_chars: int = 10**9) -> dict[str, int]:
    ok = [p for p in paras if MIN_CHARS <= len(p["text"]) <= max_chars]
    return dict(Counter(p["bucket"] for p in ok))


# ---------------------------------------------------------------- decontamination
def tok(s: str) -> list[str]:
    return re.findall(r"\w+", s.lower())


def shingles(s: str, n: int = 8) -> set[tuple[str, ...]]:
    t = tok(s)
    if len(t) < n:
        return {tuple(t)}
    return {tuple(t[i : i + n]) for i in range(len(t) - n + 1)}


def find_collisions(train: list[dict[str, Any]], ev: list[dict[str, Any]], thr: float) -> tuple[list[dict[str, Any]], int, float, list[dict[str, Any]]]:
    inv: dict[tuple[str, ...], set[int]] = defaultdict(set)
    ev_sh = [shingles(e["text"]) for e in ev]
    for j, sh in enumerate(ev_sh):
        for g in sh:
            inv[g].add(j)
    hits: list[dict[str, Any]] = []
    ngram_pairs: list[dict[str, Any]] = []
    shared_any = 0

    max_j = 0.0
    for i, tr in enumerate(train):
        sh = shingles(tr["text"])
        cands: set[int] = set()
        for g in sh:
            cands |= inv.get(g, set())
        if cands:
            shared_any += 1
        for j in cands:
            jac = len(sh & ev_sh[j]) / len(sh | ev_sh[j])
            ngram_pairs.append({"train_index": i, "train_key": [tr["rfc_number"], tr["pn"]],
                                "eval_key": [ev[j]["rfc_number"], ev[j]["pn"]],
                                "shared_8grams": len(sh & ev_sh[j]), "jaccard": round(jac, 4)})
            max_j = max(max_j, jac)
            if jac >= thr:
                hits.append({"train_index": i, "train_key": [tr["rfc_number"], tr["pn"]],
                             "eval_key": [ev[j]["rfc_number"], ev[j]["pn"]], "jaccard": round(jac, 4)})
    return hits, shared_any, max_j, ngram_pairs


# ---------------------------------------------------------------- main
def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download cached files")
    ap.add_argument("--n-candidate-families", type=int, default=60)
    ap.add_argument("--jaccard", type=float, default=0.80)
    args = ap.parse_args()
    rng = random.Random(SEED)

    entries, adj = load_index(args.refresh)
    comp = components(adj)
    fam = lambda n: comp.get(n, n)  # noqa: E731

    def eligible(n: int) -> bool:
        e = entries.get(n)
        return bool(e and n >= 8651 and e["status"] in STD_TRACK and e["stream"] == "IETF" and not e["obsoleted_by"])

    # ---- eval families
    for n in DEFAULT_EVAL:
        assert eligible(n), f"default eval RFC {n} not eligible: {entries.get(n)}"
    eval_fams = [fam(n) for n in DEFAULT_EVAL]
    assert len(set(eval_fams)) == N_EVAL_RFC, f"eval families overlap via obsoletes/updates graph: {eval_fams}"
    eval_members = {n for n, c in comp.items() if c in set(eval_fams)}

    # ---- candidate train families: one largest eligible RFC per family
    best: dict[int, int] = {}
    for n in entries:
        if eligible(n) and fam(n) not in eval_fams:
            c = fam(n)
            if c not in best or entries[n]["pages"] > entries[best[c]]["pages"]:
                best[c] = n
    cands = sorted(best.values(), key=lambda n: (-entries[n]["pages"], n))[: args.n_candidate_families]
    print(f"eligible train families: {len(best)}; downloading top {len(cands)} by page count")

    parsed: dict[int, dict[str, Any]] = {}
    for n in DEFAULT_EVAL + cands:
        try:
            parsed[n] = parse_rfc(n, args.refresh)
        except Exception as ex:  # noqa: BLE001
            if n in DEFAULT_EVAL:
                raise
            print(f"  skip RFC {n}: {ex}")
    for n in DEFAULT_EVAL:
        assert parsed[n]["has_8174"], f"eval RFC {n} lacks RFC 8174 phrase"

    # ---- eval sampling (per RFC quotas)
    # RFC 9449 is small (151 paras -> strict <20% cap = 30 incl. its 1 boilerplate row), so quotas are
    # fixed per RFC in DEFAULT_EVAL order [9110, 9000, 9449, 9421]; totals 32/32/24/32 = 120 (+4 sanity).
    # 9449 was cut from 30 to 24 rows because 30 rows exceeded 20% of its CHARACTERS (20.98%).
    ev_norm_q = [21, 20, 15, 19]
    ev_neg_q = [11, 12, 9, 13]
    assert sum(ev_norm_q) == EVAL_NORM and sum(ev_neg_q) == EVAL_NEG
    eval_rows: list[dict[str, Any]] = []
    sanity_rows: list[dict[str, Any]] = []
    for i, n in enumerate(DEFAULT_EVAL):
        paras = parsed[n]["paras"]
        picked = sample_rfc(paras, ev_norm_q[i], ev_neg_q[i], rng, strat=True)
        boiler = [p for p in paras if p["bucket"] == "bcp14_boilerplate"]
        rng.shuffle(boiler)
        sb = boiler[:2]
        for p in picked:
            eval_rows.append({**p, "split": "eval"})
        for p in sb:
            sanity_rows.append({**p, "split": "boilerplate_sanity"})
    sanity_rows = sanity_rows[:MAX_BOILER_SANITY]
    assert MIN_BOILER_SANITY <= len(sanity_rows) <= MAX_BOILER_SANITY, f"boilerplate sanity rows: {len(sanity_rows)}"
    assert len(eval_rows) == EVAL_NORM + EVAL_NEG, f"eval rows {len(eval_rows)} != 120"

    # ---- train family selection (by EFFECTIVE capacity under paragraph AND character share caps)
    def build_train(n: int, q: int, r: random.Random) -> list[dict[str, Any]]:
        paras = parsed[n]["paras"]
        a = avail(paras, TRAIN_MAX_CHARS)
        n_norm = min(round(q * TRAIN_NORM_FRAC), a.get("normative_candidate", 0))
        picked = [{**p, "split": "train"} for p in sample_rfc(paras, n_norm, q - n_norm, r, strat=False, max_chars=TRAIN_MAX_CHARS)]
        tot_chars = sum(len(p["text"]) for p in paras)
        while picked and sum(len(p["text"]) for p in picked) / tot_chars > TRAIN_CHAR_CAP:
            picked.remove(max(picked, key=lambda p: len(p["text"])))  # drop longest until char share OK
        return picked

    def raw_cap(n: int) -> int:
        a = avail(parsed[n]["paras"], TRAIN_MAX_CHARS)
        return min(train_cap(len(parsed[n]["paras"])), int(a.get("normative_candidate", 0) / TRAIN_NORM_FRAC))

    qual = []
    for n, p in parsed.items():
        if n in DEFAULT_EVAL or not p["has_8174"]:
            continue
        if TOPIC_BLOCK.search(entries[n]["title"]) or n in TRAIN_BLOCK_RFCS:
            print(f"  topic-blocked from train: RFC {n} {entries[n]['title'][:60]}")
            continue
        a = avail(p["paras"], TRAIN_MAX_CHARS)
        if a.get("normative_candidate", 0) >= 25 and a.get("lowercase_trap", 0) + a.get("other_non_normative", 0) >= 15:
            qual.append(n)
    eff = {n: len(build_train(n, raw_cap(n), random.Random(SEED + n))) for n in qual}
    best_fam: dict[int, int] = {}
    for n in sorted(qual, key=lambda x: (-eff[x], x)):
        best_fam.setdefault(fam(n), n)
    qual = list(best_fam.values())
    print(f"qualified distinct train families: {len(qual)}")
    assert len(qual) >= N_TRAIN_RFC, f"only {len(qual)} distinct qualified families"
    train_rfcs = sorted(qual[:N_TRAIN_RFC])
    assert len({fam(n) for n in train_rfcs}) == N_TRAIN_RFC
    assert not ({fam(n) for n in train_rfcs} & set(eval_fams))
    train_rows: list[dict[str, Any]] = []
    for n in train_rfcs:
        train_rows += build_train(n, raw_cap(n), rng)
    print(f"train rows before decontamination: {len(train_rows)} (effective capacity of selected RFCs: {sum(eff[n] for n in train_rfcs)})")
    assert len(train_rows) <= 1800
    # ---- STRICT decontamination: drop train row if it shares ANY 8-gram with eval/sanity OR Jaccard >= thr
    ev_all = eval_rows + sanity_rows
    hits, shared_any, max_j, ngram_pairs = find_collisions(train_rows, ev_all, args.jaccard)
    drop_idx = {h["train_index"] for h in hits} | {h["train_index"] for h in ngram_pairs}
    n_before = len(train_rows)
    train_rows = [r for i, r in enumerate(train_rows) if i not in drop_idx]
    hits2, shared2, max_j2, ngram2 = find_collisions(train_rows, ev_all, args.jaccard)
    assert not hits2 and not ngram2, "overlaps remain after decontamination"
    exact_dups = len({norm_ws(r["text"]) for r in train_rows} & {norm_ws(r["text"]) for r in eval_rows + sanity_rows})
    assert exact_dups == 0
    key_overlap = {(r["rfc_number"], r["pn"]) for r in train_rows} & {(r["rfc_number"], r["pn"]) for r in eval_rows + sanity_rows}
    assert not key_overlap
    rng.shuffle(train_rows)

    # ---- hard invariants: per-RFC share, dedupe, counts
    per_rfc: list[dict[str, Any]] = []
    for split, rows, rfcs in (("train", train_rows, train_rfcs), ("eval", eval_rows + sanity_rows, DEFAULT_EVAL)):
        for n in rfcs:
            sel = [r for r in rows if r["rfc_number"] == n]
            tot = len(parsed[n]["paras"])
            share = len(sel) / tot
            chars = sum(len(r["text"]) for r in sel)
            tot_chars = sum(len(p["text"]) for p in parsed[n]["paras"])
            cshare = chars / tot_chars
            assert share < SHARE_LIMIT, f"RFC {n} sampled paragraph share {share:.4f} >= 20%"
            assert cshare < SHARE_LIMIT, f"RFC {n} sampled char share {cshare:.4f} >= 20%"
            if split == "train":
                assert share <= TRAIN_SHARE_CAP and cshare <= TRAIN_CHAR_CAP, f"RFC {n} train share cap exceeded"
            per_rfc.append({
                "split": split, "rfc_number": n, "title": entries[n]["title"], "family_id": fam(n),
                "family_size": sum(1 for c in comp.values() if c == fam(n)) or 1,
                "total_paragraphs": tot, "sampled": len(sel), "share_pct": round(100 * share, 2), "char_share_pct": round(100 * cshare, 2),
                "buckets_in_rfc": dict(Counter(p["bucket"] for p in parsed[n]["paras"])),
                "buckets_sampled": dict(Counter(r["bucket"] for r in sel)),
                "has_8174": parsed[n]["has_8174"],
            })
    assert MIN_TRAIN_ROWS <= len(train_rows) <= 1800, f"train rows {len(train_rows)} outside {MIN_TRAIN_ROWS}-1800"
    topic_hits = [n for n in train_rfcs if TOPIC_BLOCK.search(entries[n]["title"]) or n in TRAIN_BLOCK_RFCS]
    assert not topic_hits, f"blocked topics in train: {topic_hits}"
    assert sum(r["bucket"] == "bcp14_boilerplate" for r in train_rows) <= 10
    assert N_TRAIN_RFC == len({r["rfc_number"] for r in train_rows})

    write_jsonl(PROC / "train_unlabeled.jsonl", train_rows)
    write_jsonl(EVAL / "eval_unlabeled.jsonl", eval_rows)
    write_jsonl(EVAL / "boilerplate_sanity.jsonl", sanity_rows)

    report = {
        "method": "8-gram word shingles (lowercased \\w+ tokens); collision if Jaccard >= threshold",
        "jaccard_threshold": args.jaccard,
        "ngram": 8,
        "train_rows_before": n_before,
        "eval_rows_compared": len(eval_rows) + len(sanity_rows),
        "rule": "drop train row if it shares ANY 8-gram with eval/sanity OR Jaccard >= threshold",
        "train_rows_sharing_any_8gram_with_eval": shared_any,
        "max_jaccard_before_filter": round(max_j, 4),
        "jaccard_collisions_found": len(hits),
        "ngram_overlap_pairs_found": len(ngram_pairs),
        "ngram_overlap_pairs": ngram_pairs,
        "ngram_overlaps_remaining": len(ngram2),
        "jaccard_collisions_remaining": len(hits2),
        "train_rows_dropped": len(drop_idx),
        "jaccard_collision_pairs": hits,
        "train_rows_after": len(train_rows),
        "remaining_collisions": len(hits2),
        "max_jaccard_after_filter": round(max_j2, 4),
        "exact_text_overlaps_after": exact_dups,
        "rfc_pn_key_overlaps_after": len(key_overlap),
        "family_disjoint": True,
        "train_rfcs": train_rfcs,
        "eval_rfcs": DEFAULT_EVAL,
        "leaks": 0,
    }
    (PROC / "decontamination_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (PROC / "corpus_stats.json").write_text(json.dumps({
        "seed": SEED, "per_rfc": per_rfc, "train_rows": len(train_rows), "eval_rows": len(eval_rows),
        "boilerplate_sanity_rows": len(sanity_rows),
        "train_bucket_counts": dict(Counter(r["bucket"] for r in train_rows)),
        "eval_bucket_counts": dict(Counter(r["bucket"] for r in eval_rows)),
        "sanity_bucket_counts": dict(Counter(r["bucket"] for r in sanity_rows)),
    }, indent=2), encoding="utf-8")

    # ---- console summary
    print("\nsplit  RFC   total  sampled  share%  family  title")
    for r in per_rfc:
        print(f"{r['split']:<6} {r['rfc_number']:<5} {r['total_paragraphs']:>5} {r['sampled']:>7} {r['share_pct']:>6}% {r['char_share_pct']:>6}%  fam{r['family_id']:<6} {r['title']}")
    print("max paragraph share %:", max(r["share_pct"] for r in per_rfc), " max char share %:", max(r["char_share_pct"] for r in per_rfc))
    print("max train paragraph/char share %:", max(r["share_pct"] for r in per_rfc if r["split"] == "train"), max(r["char_share_pct"] for r in per_rfc if r["split"] == "train"))
    print("train buckets:", dict(Counter(r["bucket"] for r in train_rows)), "rows:", len(train_rows))
    print("eval buckets:", dict(Counter(r["bucket"] for r in eval_rows)), "rows:", len(eval_rows))
    print("sanity buckets:", dict(Counter(r["bucket"] for r in sanity_rows)), "rows:", len(sanity_rows))
    print(f"decontamination: dropped {len(drop_idx)}, remaining leaks {len(hits2)}")


if __name__ == "__main__":
    main()
