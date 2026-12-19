"""Phase 4.3–4.4 — Generate baseline predictions on eval/eval_unlabeled.jsonl + eval/boilerplate_sanity.jsonl.

NEVER reads or writes eval/gold_labels.jsonl.
Uses the exact prompt template from docs/INFERENCE_PROMPT.txt.

Baselines:
  --only regex    -> eval/preds_regex.jsonl         (deterministic RFC 2119/8174 regex + clause heuristic; 0 credits)
  --only hosted   -> eval/preds_hosted_large.jsonl  (qwen3.5-397b via Adaption Responses API; <1 credit for 124 rows)
  --only base_4b  -> eval/preds_base_4b.jsonl       (stock Qwen/Qwen3.5-4B, greedy decoding, NO grammar constraints)
  --only all      -> runs regex + hosted (and base_4b if CUDA GPU is available)
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
EVAL_PATH = ROOT / "eval" / "eval_unlabeled.jsonl"
SANITY_PATH = ROOT / "eval" / "boilerplate_sanity.jsonl"
PROMPT_PATH = ROOT / "docs" / "INFERENCE_PROMPT.txt"

OUT_REGEX = ROOT / "eval" / "preds_regex.jsonl"
OUT_BASE_4B = ROOT / "eval" / "preds_base_4b.jsonl"
OUT_HOSTED = ROOT / "eval" / "preds_hosted_large.jsonl"

HOSTED_MODEL = "qwen3.5-397b"
BASE_MODEL = "Qwen/Qwen3.5-4B"

UPPER_KW = re.compile(
    r"\b(MUST NOT|SHALL NOT|SHOULD NOT|NOT RECOMMENDED|MUST|REQUIRED|SHALL|SHOULD|RECOMMENDED|MAY|OPTIONAL)\b"
)
BOILER_RE = re.compile(
    r"(key\s*words.*(BCP\s*14|RFC\s*2119|RFC\s*8174).*interpreted|"
    r"when,\s*and\s*only\s*when,\s*they\s*appear\s*in\s*all\s*capitals)",
    re.I | re.S,
)
COND_LEAD_RE = re.compile(
    r"^((?:If|When|Unless|Whenever|Once|Where|While|Before|After|In the event|In case|Provided that)\b[^,;]*)",
    re.I,
)
COND_TRAIL_RE = re.compile(
    r"\b((?:if|when|unless|whenever|only if|provided that)\b[^.;]*)$",
    re.I,
)
PASSIVE_ACTION_RE = re.compile(r"^be\s+\w+(?:ed|en|t)\b", re.I)


def nw(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def load_eval_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in (EVAL_PATH, SANITY_PATH):
        assert p.exists(), f"Missing {p}"
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    assert len(rows) == 124, f"Expected 124 eval+sanity rows, got {len(rows)}"
    return rows


def load_system_prompt() -> str:
    assert PROMPT_PATH.exists(), f"Missing {PROMPT_PATH}"
    return PROMPT_PATH.read_text(encoding="utf-8").strip()


def make_user_input(row: dict[str, Any]) -> str:
    return f"Section title: {row['section_title']}\n\nParagraph:\n{row['text']}"


# ------------------------------------------------------------------ Baseline 1: Regex + Heuristic
def split_sentences(text: str) -> list[str]:
    # Simple sentence splitter preserving verbatim spans
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\"])", nw(text))
    return [p.strip() for p in parts if p.strip()]


def regex_extract(paragraph: str) -> list[dict[str, Any]]:
    p = nw(paragraph)
    if BOILER_RE.search(p) or not UPPER_KW.search(p):
        return []
    out: list[dict[str, Any]] = []
    for sent in split_sentences(p):
        quote = sent[:-1].strip() if sent.endswith(".") else sent
        matches = list(UPPER_KW.finditer(quote))
        if not matches:
            continue
        for idx, m in enumerate(matches):
            mod = m.group(1)
            before = quote[: m.start()].strip()
            after_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(quote)
            raw_after = quote[m.end() : after_end].strip()
            # Trim trailing conjunction/punctuation before next clause
            action = re.sub(r"[,;:\s]+(?:and|or|but)?\s*$", "", raw_after).strip()
            if not action:
                action = quote[m.end() :].strip()
            if not action:
                continue
            # Condition heuristic
            cond: str | None = None
            cm = COND_LEAD_RE.match(before)
            if cm:
                cond = cm.group(1).strip()
            else:
                tm = COND_TRAIL_RE.search(action)
                if tm:
                    cond = tm.group(1).strip()
            # Actor heuristic (null on passive voice)
            actor: str | None = None
            if not PASSIVE_ACTION_RE.match(action):
                subj = before
                if cond and subj.startswith(cond):
                    subj = subj[len(cond) :].lstrip(" ,;:")
                # Take the final clause subject after any comma/semicolon/conjunction
                subj = re.split(r"[;,]|\band\b|\bor\b", subj)[-1].strip()
                if subj and subj in p and len(subj.split()) <= 10:
                    actor = subj
            if quote in p and action in quote and (actor is None or actor in p) and (cond is None or cond in p):
                out.append(
                    {
                        "quote": quote,
                        "modality": mod,
                        "actor": actor,
                        "condition": cond,
                        "action": action,
                    }
                )
    return out


def run_regex(rows: list[dict[str, Any]]) -> None:
    preds = []
    non_empty = 0
    for r in rows:
        objs = regex_extract(r["text"])
        if objs:
            non_empty += 1
        preds.append(
            {
                "rfc_number": r["rfc_number"],
                "pn": r["pn"],
                "split": r["split"],
                "bucket": r["bucket"],
                "model": "regex-heuristic-v1",
                "raw_completion": json.dumps(objs, ensure_ascii=False, separators=(",", ":")),
            }
        )
    OUT_REGEX.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in preds), encoding="utf-8")
    print(f"[Baseline 1 - Regex] Wrote {len(preds)} predictions to {OUT_REGEX} (non-empty={non_empty}, empty={len(preds)-non_empty})", flush=True)


# ------------------------------------------------------------------ Baseline 3: Hosted qwen3.5-397b
def dump(obj: Any) -> Any:
    return obj.model_dump() if hasattr(obj, "model_dump") else getattr(obj, "__dict__", repr(obj))


def extract_usage(resp: Any) -> dict[str, int]:
    u = getattr(resp, "usage", None)
    if u is None:
        return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    d = dump(u) if not isinstance(u, dict) else u
    inp = int(d.get("input_tokens") or d.get("prompt_tokens") or 0)
    out = int(d.get("output_tokens") or d.get("completion_tokens") or 0)
    return {"input_tokens": inp, "output_tokens": out, "total_tokens": int(d.get("total_tokens") or (inp + out))}


def call_hosted_with_retry(client: Any, instructions: str, user_input: str, max_retries: int = 12) -> tuple[str, dict[str, int]]:
    delay = 2.0
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = client.responses.create(
                model=HOSTED_MODEL,
                instructions=instructions,
                input=user_input,
                temperature=0.0,
                max_output_tokens=6144,
                store=False,
            )
            return str(getattr(resp, "output_text", "") or "").strip(), extract_usage(resp)
        except Exception as e:
            last_err = e
            msg = str(e).lower()
            if "temperature" in msg and attempt == 0:
                try:
                    resp = client.responses.create(
                        model=HOSTED_MODEL,
                        instructions=instructions,
                        input=user_input,
                        max_output_tokens=6144,
                        store=False,
                    )
                    return str(getattr(resp, "output_text", "") or "").strip(), extract_usage(resp)
                except Exception as e2:
                    last_err = e2
            retryable = any(k in msg for k in ("429", "500", "502", "503", "504", "timeout", "rate", "overloaded", "connection"))
            if not retryable or attempt == max_retries - 1:
                raise
            sleep_s = (60.0 if "429" in msg or "rate" in msg else delay * (2 ** min(attempt, 5))) + random.uniform(0.5, 3.0)
            time.sleep(min(sleep_s, 70.0))
    raise RuntimeError(f"Exhausted retries: {last_err}")


def run_hosted(rows: list[dict[str, Any]], workers: int) -> None:
    sys_prompt = load_system_prompt()
    est_in_chars = sum(len(sys_prompt) + len(make_user_input(r)) for r in rows)
    est_in_tokens = est_in_chars // 4
    print(f"[Baseline 3 - {HOSTED_MODEL}] Token estimate for {len(rows)} rows: ~{est_in_tokens:,} input tokens (<1 credit).", flush=True)

    existing: dict[tuple[int, str], dict[str, Any]] = {}
    if OUT_HOSTED.exists():
        for line in OUT_HOSTED.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("model") == HOSTED_MODEL:
                    existing[(rec["rfc_number"], rec["pn"])] = rec

    todo = [r for r in rows if (r["rfc_number"], r["pn"]) not in existing]
    print(f"[Baseline 3 - {HOSTED_MODEL}] {len(existing)} cached, {len(todo)} to run (workers={workers})", flush=True)

    load_dotenv(ROOT / ".env")
    from adaption import Adaption

    client = Adaption(max_retries=6, timeout=180.0)
    lock = threading.Lock()
    done = len(existing)

    def _work(r: dict[str, Any]) -> dict[str, Any]:
        raw, usage = call_hosted_with_retry(client, sys_prompt, make_user_input(r))
        return {
            "rfc_number": r["rfc_number"],
            "pn": r["pn"],
            "split": r["split"],
            "bucket": r["bucket"],
            "model": HOSTED_MODEL,
            "raw_completion": raw,
            "usage": usage,
        }

    if todo:
        failed_rows: list[tuple[dict[str, Any], str]] = []
        with OUT_HOSTED.open("a", encoding="utf-8", newline="\n") as fout:
            def _work_and_save(r: dict[str, Any]) -> dict[str, Any]:
                rec = _work(r)
                with lock:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    existing[(rec["rfc_number"], rec["pn"])] = rec
                    nonlocal done
                    done += 1
                    if done % 15 == 0 or done == len(rows):
                        print(f"  [{HOSTED_MODEL}] progress: {done}/{len(rows)}", flush=True)
                return rec

            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(_work_and_save, r): r for r in todo}
                for fut in as_completed(futs):
                    try:
                        fut.result()
                    except Exception as exc:
                        r = futs[fut]
                        failed_rows.append((r, str(exc)))
                        print(f"  [{HOSTED_MODEL}] WARN failed RFC {r['rfc_number']} {r['pn']}: {exc}", flush=True)
        # One sequential retry pass for any straggler failures
        if failed_rows:
            print(f"  [{HOSTED_MODEL}] Retrying {len(failed_rows)} straggler rows sequentially...", flush=True)
            with OUT_HOSTED.open("a", encoding="utf-8", newline="\n") as fout:
                for r, _ in failed_rows:
                    rec = _work(r)
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    existing[(rec["rfc_number"], rec["pn"])] = rec
                    done += 1
                    print(f"  [{HOSTED_MODEL}] retry progress: {done}/{len(rows)}", flush=True)

    # Rewrite in canonical order
    ordered = [existing[(r["rfc_number"], r["pn"])] for r in rows]
    OUT_HOSTED.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in ordered), encoding="utf-8")
    tot_in = sum(x["usage"]["input_tokens"] for x in ordered)
    tot_out = sum(x["usage"]["output_tokens"] for x in ordered)
    print(f"[Baseline 3 - {HOSTED_MODEL}] Done! {len(ordered)} rows saved to {OUT_HOSTED} | tokens in={tot_in:,} out={tot_out:,}", flush=True)


# ------------------------------------------------------------------ Baseline 2: Stock Qwen/Qwen3.5-4B
def run_base_4b(rows: list[dict[str, Any]], allow_cpu: bool) -> None:
    import torch

    if not torch.cuda.is_available() and not allow_cpu:
        print(
            "[Baseline 2 - Qwen/Qwen3.5-4B] SKIPPED locally: no CUDA GPU detected on this machine "
            "(and qwen3.5-4b is not hosted on Adaption Responses API). "
            "Run `python scripts/05_eval_baselines.py --only base_4b` on a Colab/Kaggle GPU in Phase 5 alongside NormSpec-4B.",
            flush=True,
        )
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys_prompt = load_system_prompt()
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype="auto", device_map="auto")
    model.eval()

    existing: dict[tuple[int, str], dict[str, Any]] = {}
    if OUT_BASE_4B.exists():
        for line in OUT_BASE_4B.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                existing[(rec["rfc_number"], rec["pn"])] = rec

    with OUT_BASE_4B.open("a", encoding="utf-8", newline="\n") as fout:
        for i, r in enumerate(rows, 1):
            key = (r["rfc_number"], r["pn"])
            if key in existing:
                continue
            prompt_text = f"{sys_prompt}\n\n{make_user_input(r)}"
            if hasattr(tok, "apply_chat_template") and tok.chat_template:
                msgs = [{"role": "user", "content": prompt_text}]
                text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            else:
                text = prompt_text
            inputs = tok(text, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out_ids = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
            gen = tok.decode(out_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            rec = {
                "rfc_number": r["rfc_number"],
                "pn": r["pn"],
                "split": r["split"],
                "bucket": r["bucket"],
                "model": BASE_MODEL,
                "raw_completion": gen,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            existing[key] = rec
            if i % 20 == 0 or i == len(rows):
                print(f"  [{BASE_MODEL}] progress: {i}/{len(rows)}", flush=True)

    ordered = [existing[(r["rfc_number"], r["pn"])] for r in rows]
    OUT_BASE_4B.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in ordered), encoding="utf-8")
    print(f"[Baseline 2 - {BASE_MODEL}] Done! {len(ordered)} rows saved to {OUT_BASE_4B}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["regex", "hosted", "base_4b", "all"], default="all")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--allow-cpu", action="store_true")
    args = ap.parse_args()

    rows = load_eval_rows()
    if args.only in ("regex", "all"):
        run_regex(rows)
    if args.only in ("hosted", "all"):
        run_hosted(rows, workers=args.workers)
    if args.only in ("base_4b", "all"):
        run_base_4b(rows, allow_cpu=args.allow_cpu)


if __name__ == "__main__":
    main()
