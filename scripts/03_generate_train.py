"""Phase 2.4 / 3.1–3.4 — train label generation via Adaption Responses API (or adapt estimate).

Modes:
  --pilot            : (Phase 2.4) upload 20-row sample + datasets.adapt(estimate=True)
  --pilot-responses  : (Phase 3.0) run 20 stratified pilot rows on glm-5.3-flash & deepseek-v4.1-flash-1017
  --full             : (Phase 3.1-3.4) full generation + 1 verifier-guided retry + verify + format + upload
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "processed" / "train_unlabeled.jsonl"
PILOT = ROOT / "data" / "processed" / "pilot_20.jsonl"
PILOT_KEYS = ROOT / "data" / "processed" / "pilot_20_keys.jsonl"
BLUEPRINT = ROOT / "docs" / "BLUEPRINT.md"
INFERENCE_PROMPT_PATH = ROOT / "docs" / "INFERENCE_PROMPT.txt"
CREDIT_LOG = ROOT / "logs" / "credit_probes.json"
RUNS_LOG = ROOT / "logs" / "runs_log.json"
PILOT_RESP_LOG = ROOT / "logs" / "responses_pilot.json"

RAW_OUT = ROOT / "data" / "processed" / "train_raw_responses.jsonl"
RETRY_OUT = ROOT / "data" / "processed" / "train_retry_responses.jsonl"
VERIFIED_OUT = ROOT / "data" / "processed" / "train_verified.jsonl"
STATS_OUT = ROOT / "data" / "processed" / "verification_stats.json"
AUTOSCIENTIST_OUT = ROOT / "data" / "processed" / "train_autoscientist.jsonl"

N_PILOT, N_NORM = 20, 14
PILOT_MODELS = ["glm-5.3-flash", "deepseek-v4.1-flash-1017"]

INFERENCE_SYSTEM_PROMPT = (
    "Extract all RFC 2119/8174 normative requirements expressed with UPPERCASE keywords "
    "(MUST, MUST NOT, REQUIRED, SHALL, SHALL NOT, SHOULD, SHOULD NOT, RECOMMENDED, NOT RECOMMENDED, MAY, OPTIONAL) "
    "from the IETF RFC paragraph below.\n"
    "Output ONLY a raw JSON array (no markdown fences, no commentary). Output [] if there are no uppercase normative requirements "
    "(abstain on lowercase must/should/may, BCP 14 boilerplate, examples, and descriptive prose).\n"
    "Emit one object per distinct normative clause with exact keys: quote, modality, actor, condition, action.\n"
    "Rules:\n"
    "- Prefer two-word modalities (MUST NOT, SHALL NOT, SHOULD NOT, NOT RECOMMENDED) over single-word forms.\n"
    "- quote: shortest contiguous verbatim clause containing the keyword, actor (if stated), action, and in-clause condition (no trailing period).\n"
    "- actor: verbatim subject noun phrase, or null if passive/omitted.\n"
    "- condition: verbatim triggering clause/phrase (may be from another sentence in the paragraph), or null if unconditional.\n"
    "- action: verbatim verb phrase starting IMMEDIATELY AFTER the modality keyword (do not include the modality keyword).\n"
    "- Every non-null span must be an exact verbatim substring of the paragraph."
)


def _load_verifier() -> Any:
    spec = importlib.util.spec_from_file_location("verify_labels", ROOT / "scripts" / "02_verify_labels.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["verify_labels"] = mod
    spec.loader.exec_module(mod)
    return mod


def make_user_input(row: dict[str, Any]) -> str:
    return f"Section title: {row['section_title']}\n\nParagraph:\n{row['text']}"


def make_sft_prompt(row: dict[str, Any]) -> str:
    return f"{INFERENCE_SYSTEM_PROMPT}\n\n{make_user_input(row)}"


def read_jsonl(p: Path) -> list[dict[str, Any]]:
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def stratified_pilot(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rng = random.Random(SEED)
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by[r["bucket"]].append(r)
    want = {"normative_candidate": N_NORM, "lowercase_trap": 3, "other_non_normative": N_PILOT - N_NORM - 3}
    out: list[dict[str, Any]] = []
    for b, k in want.items():
        pool = sorted(by[b], key=lambda r: (r["rfc_number"], r["pn"]))
        rng.shuffle(pool)
        out += pool[:k]
    assert len(out) == N_PILOT, len(out)
    assert len({(r["rfc_number"], r["pn"]) for r in out}) == N_PILOT
    return out


def append_json_list(path: Path, entry: dict[str, Any]) -> None:
    data: list[Any] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    data.append(entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def dump(obj: Any) -> Any:
    return obj.model_dump() if hasattr(obj, "model_dump") else getattr(obj, "__dict__", repr(obj))


def extract_usage(resp: Any) -> dict[str, int]:
    u = getattr(resp, "usage", None)
    if u is None:
        return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    d = dump(u) if not isinstance(u, dict) else u
    inp = int(d.get("input_tokens") or d.get("prompt_tokens") or 0)
    out = int(d.get("output_tokens") or d.get("completion_tokens") or 0)
    tot = int(d.get("total_tokens") or (inp + out))
    return {"input_tokens": inp, "output_tokens": out, "total_tokens": tot}


def call_responses_with_retry(
    client: Any,
    model: str,
    instructions: str,
    user_input: str,
    max_retries: int = 12,
) -> tuple[str, dict[str, int]]:
    delay = 2.0
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = client.responses.create(
                model=model,
                instructions=instructions,
                input=user_input,
                temperature=0.0,
                max_output_tokens=6144,
                store=False,
            )
            text = getattr(resp, "output_text", None)
            if text is None:
                d = dump(resp)
                text = json.dumps(d)
            return str(text).strip(), extract_usage(resp)
        except Exception as e:
            last_err = e
            msg = str(e).lower()
            if "temperature" in msg and attempt == 0:
                try:
                    resp = client.responses.create(
                        model=model,
                        instructions=instructions,
                        input=user_input,
                        max_output_tokens=6144,
                        store=False,
                    )
                    return str(getattr(resp, "output_text", "")).strip(), extract_usage(resp)
                except Exception as e2:
                    last_err = e2
            retryable = any(k in msg for k in ("429", "500", "502", "503", "504", "timeout", "rate", "overloaded", "connection"))
            if not retryable or attempt == max_retries - 1:
                raise
            sleep_s = (60.0 if "429" in msg or "rate" in msg else delay * (2 ** min(attempt, 5))) + random.uniform(0.5, 3.0)
            time.sleep(min(sleep_s, 70.0))
    raise RuntimeError(f"Exhausted retries: {last_err}")


def pilot_responses(models: list[str], workers: int) -> None:
    verifier = _load_verifier()
    train = read_jsonl(TRAIN)
    rows = stratified_pilot(train)
    blueprint = BLUEPRINT.read_text(encoding="utf-8")

    load_dotenv(ROOT / ".env")
    import logging
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("adaption").setLevel(logging.WARNING)
    from adaption import Adaption

    client = Adaption(max_retries=6)
    summary: dict[str, Any] = {"timestamp": datetime.now(timezone.utc).isoformat(), "n_rows": len(rows), "models": {}}

    for model in models:
        print(f"\n=== Running 20-row Responses API pilot on {model} ===", flush=True)
        t0 = time.time()
        results: list[dict[str, Any]] = []
        tot_in = tot_out = 0
        passed = 0
        fences = 0
        err_counts: Counter[str] = Counter()

        def _work(idx_row: tuple[int, dict[str, Any]]) -> dict[str, Any]:
            idx, r = idx_row
            out_text, usage = call_responses_with_retry(client, model, blueprint, make_user_input(r))
            v = verifier.verify(r["text"], out_text)
            return {
                "idx": idx,
                "rfc_number": r["rfc_number"],
                "pn": r["pn"],
                "bucket": r["bucket"],
                "ok": v.ok,
                "errors": v.errors,
                "repairs": v.repairs,
                "n_objects": len(v.objects),
                "output": out_text,
                "usage": usage,
            }

        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_work, (i, r)) for i, r in enumerate(rows)]
            for fut in as_completed(futs):
                res = fut.result()
                results.append(res)
                tot_in += res["usage"]["input_tokens"]
                tot_out += res["usage"]["output_tokens"]
                if res["ok"]:
                    passed += 1
                    if "stripped_markdown_fence" in res["repairs"]:
                        fences += 1
                else:
                    for e in res["errors"]:
                        k = re.sub(r"obj\[\d+\]: ", "", e).split(":")[0][:60]
                        err_counts[k] += 1

        results.sort(key=lambda x: x["idx"])
        elapsed = round(time.time() - t0, 2)
        pass_rate = round(100.0 * passed / len(rows), 1)
        m_info = {
            "passed": passed,
            "total": len(rows),
            "pass_rate_pct": pass_rate,
            "fences_repaired": fences,
            "input_tokens": tot_in,
            "output_tokens": tot_out,
            "total_tokens": tot_in + tot_out,
            "elapsed_s": elapsed,
            "error_counts": dict(err_counts),
            "rows": results,
        }
        summary["models"][model] = m_info
        print(
            f"  {model}: {passed}/{len(rows)} ({pass_rate}%) passed | fences={fences} | "
            f"tokens in={tot_in:,} out={tot_out:,} | {elapsed}s",
            flush=True,
        )
        if err_counts:
            print(f"  top errors: {dict(err_counts.most_common(5))}", flush=True)

    # Pick winner: higher pass rate, tie -> prefer glm-5.3-flash
    ranked = sorted(
        models,
        key=lambda m: (summary["models"][m]["passed"], 1 if m == "glm-5.3-flash" else 0),
        reverse=True,
    )
    summary["winner"] = ranked[0]
    PILOT_RESP_LOG.parent.mkdir(parents=True, exist_ok=True)
    PILOT_RESP_LOG.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nPilot winner: {summary['winner']} (saved {PILOT_RESP_LOG})", flush=True)


def run_full_responses(model: str, workers: int, upload: bool) -> None:
    verifier = _load_verifier()
    train = read_jsonl(TRAIN)
    assert len(train) >= 1500, f"Unexpected train size: {len(train)}"
    blueprint = BLUEPRINT.read_text(encoding="utf-8")

    load_dotenv(ROOT / ".env")
    import logging
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("adaption").setLevel(logging.WARNING)
    from adaption import Adaption

    client = Adaption(max_retries=6)
    ts_start = datetime.now(timezone.utc).isoformat()
    idem_key = f"normspec-train-responses-{model}-v1"

    # ---- Pass 1: checkpointed concurrent generation
    existing: dict[tuple[int, str], dict[str, Any]] = {}
    for r in read_jsonl(RAW_OUT):
        if r.get("model") == model and "completion" in r:
            existing[(r["rfc_number"], r["pn"])] = r

    todo = [r for r in train if (r["rfc_number"], r["pn"]) not in existing]
    print(f"Pass 1 ({model}): {len(existing)} cached, {len(todo)} to generate (workers={workers})", flush=True)

    lock = threading.Lock()
    done_count = len(existing)
    t0 = time.time()

    def _gen_one(row: dict[str, Any]) -> dict[str, Any]:
        out_text, usage = call_responses_with_retry(client, model, blueprint, make_user_input(row))
        return {
            "rfc_number": row["rfc_number"],
            "pn": row["pn"],
            "section_title": row["section_title"],
            "text": row["text"],
            "bucket": row["bucket"],
            "model": model,
            "completion": out_text,
            "usage": usage,
        }

    RAW_OUT.parent.mkdir(parents=True, exist_ok=True)
    if todo:
        with RAW_OUT.open("a", encoding="utf-8", newline="\n") as fout:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(_gen_one, r): r for r in todo}
                for fut in as_completed(futs):
                    rec = fut.result()
                    with lock:
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        existing[(rec["rfc_number"], rec["pn"])] = rec
                        done_count += 1
                        if done_count % 100 == 0 or done_count == len(train):
                            elapsed = time.time() - t0
                            rate = (done_count - (len(train) - len(todo))) / max(elapsed, 0.1)
                            print(f"  Pass 1 progress: {done_count}/{len(train)} ({rate:.1f} rows/s)", flush=True)

    # ---- Verify Pass 1
    pass1_ok: dict[tuple[int, str], tuple[dict[str, Any], Any]] = {}
    pass1_fail: list[tuple[dict[str, Any], Any]] = []
    p1_err_counts: Counter[str] = Counter()
    for r in train:
        key = (r["rfc_number"], r["pn"])
        rec = existing[key]
        v = verifier.verify(rec["text"], rec["completion"])
        if v.ok:
            pass1_ok[key] = (rec, v)
        else:
            pass1_fail.append((rec, v))
            for e in v.errors:
                k = re.sub(r"obj\[\d+\]: ", "", e).split(":")[0][:60]
                p1_err_counts[k] += 1

    print(
        f"Pass 1 verification: {len(pass1_ok)}/{len(train)} passed ({100*len(pass1_ok)/len(train):.1f}%), "
        f"{len(pass1_fail)} failed",
        flush=True,
    )

    # ---- Pass 2: 1 verifier-guided retry for failed rows (checkpointed)
    existing_retry: dict[tuple[int, str], dict[str, Any]] = {}
    for r in read_jsonl(RETRY_OUT):
        if r.get("model") == model and "completion" in r:
            existing_retry[(r["rfc_number"], r["pn"])] = r

    retry_todo = [(rec, v) for rec, v in pass1_fail if (rec["rfc_number"], rec["pn"]) not in existing_retry]
    print(f"Pass 2 retry: {len(existing_retry)} cached, {len(retry_todo)} to retry", flush=True)

    def _retry_one(rec: dict[str, Any], v: Any) -> dict[str, Any]:
        err_str = "\n".join(f"- {e}" for e in v.errors)
        retry_input = (
            f"{make_user_input(rec)}\n\n"
            f"Your previous output failed strict verification:\n{rec['completion']}\n\n"
            f"Exact verification errors:\n{err_str}\n\n"
            "Fix every error above and output ONLY the corrected raw JSON array (or [] if non-normative). "
            "Every non-null span must be an exact verbatim substring of the paragraph, and action must start immediately after the modality keyword."
        )
        out_text, usage = call_responses_with_retry(client, model, blueprint, retry_input)
        return {
            **{k: rec[k] for k in ("rfc_number", "pn", "section_title", "text", "bucket", "model")},
            "completion": out_text,
            "usage": usage,
            "pass1_errors": v.errors,
        }

    if retry_todo:
        r_done = 0
        with RETRY_OUT.open("a", encoding="utf-8", newline="\n") as fout:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(_retry_one, rec, v): rec for rec, v in retry_todo}
                for fut in as_completed(futs):
                    rec = fut.result()
                    with lock:
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        existing_retry[(rec["rfc_number"], rec["pn"])] = rec
                        r_done += 1
                        if r_done % 50 == 0 or r_done == len(retry_todo):
                            print(f"  Pass 2 progress: {r_done}/{len(retry_todo)}", flush=True)

    # ---- Final verification & aggregation
    verified_rows: list[dict[str, Any]] = []
    final_fail_errors: Counter[str] = Counter()
    modality_counts: Counter[str] = Counter()
    bucket_verified: Counter[str] = Counter()
    n_retry_recovered = 0
    n_fences = 0
    n_deduped = 0
    n_empty = 0

    for r in train:
        key = (r["rfc_number"], r["pn"])
        if key in pass1_ok:
            rec, v = pass1_ok[key]
            source = "pass1"
        else:
            rec = existing_retry[key]
            v = verifier.verify(rec["text"], rec["completion"])
            source = "pass2_retry"
            if v.ok:
                n_retry_recovered += 1
        if v.ok:
            if "stripped_markdown_fence" in v.repairs:
                n_fences += 1
            if "deduplicated_identical_object" in v.repairs:
                n_deduped += 1
            clean_json = json.dumps(v.objects, ensure_ascii=False, separators=(",", ":"))
            if not v.objects:
                n_empty += 1
            for obj in v.objects:
                modality_counts[obj["modality"]] += 1
            bucket_verified[rec["bucket"]] += 1
            verified_rows.append(
                {
                    "rfc_number": rec["rfc_number"],
                    "pn": rec["pn"],
                    "section_title": rec["section_title"],
                    "text": rec["text"],
                    "bucket": rec["bucket"],
                    "source": source,
                    "completion": clean_json,
                }
            )
        else:
            for e in v.errors:
                k = re.sub(r"obj\[\d+\]: ", "", e).split(":")[0][:60]
                final_fail_errors[k] += 1

    # Sum token usage across pass 1 + pass 2
    p1_in = sum(existing[(r["rfc_number"], r["pn"])]["usage"]["input_tokens"] for r in train)
    p1_out = sum(existing[(r["rfc_number"], r["pn"])]["usage"]["output_tokens"] for r in train)
    p2_in = sum(r["usage"]["input_tokens"] for r in existing_retry.values())
    p2_out = sum(r["usage"]["output_tokens"] for r in existing_retry.values())
    tot_in = p1_in + p2_in
    tot_out = p1_out + p2_out

    n_ver = len(verified_rows)
    empty_pct = round(100.0 * n_empty / max(n_ver, 1), 2)
    stats = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "idempotency_key": idem_key,
        "total_input_rows": len(train),
        "pass1_passed": len(pass1_ok),
        "pass1_pass_rate_pct": round(100.0 * len(pass1_ok) / len(train), 2),
        "pass1_failed": len(pass1_fail),
        "pass1_error_counts": dict(p1_err_counts),
        "pass2_retried": len(pass1_fail),
        "pass2_recovered": n_retry_recovered,
        "final_verified_rows": n_ver,
        "final_pass_rate_pct": round(100.0 * n_ver / len(train), 2),
        "final_dropped_rows": len(train) - n_ver,
        "final_fail_error_counts": dict(final_fail_errors),
        "fences_repaired": n_fences,
        "deduped_objects": n_deduped,
        "empty_array_rows": n_empty,
        "empty_array_pct": empty_pct,
        "verified_by_bucket": dict(bucket_verified),
        "modality_counts": dict(sorted(modality_counts.items())),
        "total_extracted_clauses": sum(modality_counts.values()),
        "tokens": {
            "pass1_input": p1_in,
            "pass1_output": p1_out,
            "pass2_input": p2_in,
            "pass2_output": p2_out,
            "total_input": tot_in,
            "total_output": tot_out,
            "total": tot_in + tot_out,
        },
    }

    VERIFIED_OUT.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in verified_rows),
        encoding="utf-8",
    )
    STATS_OUT.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== Verification Stats ===", flush=True)
    print(json.dumps(stats, indent=2), flush=True)

    # Hard assertions
    assert 1050 <= n_ver <= 1556, f"Verified row count {n_ver} outside [1050, 1556]"

    # Save canonical inference prompt template
    INFERENCE_PROMPT_PATH.write_text(INFERENCE_SYSTEM_PROMPT + "\n", encoding="utf-8")

    # Format train_autoscientist.jsonl with exact prompt & completion columns
    sft_rows = [{"prompt": make_sft_prompt(r), "completion": r["completion"]} for r in verified_rows]
    AUTOSCIENTIST_OUT.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sft_rows),
        encoding="utf-8",
    )
    print(f"Wrote {len(sft_rows)} SFT rows to {AUTOSCIENTIST_OUT}", flush=True)

    dataset_id = None
    if upload:
        up = client.datasets.upload_file(str(AUTOSCIENTIST_OUT))
        dataset_id = getattr(up, "dataset_id", None) or getattr(up, "id", None)
        assert dataset_id, f"Upload failed: {dump(up)}"
        print(f"Uploaded to Adaption! dataset_id={dataset_id}", flush=True)
        append_json_list(
            RUNS_LOG,
            {
                "kind": "train_responses_generation_and_upload",
                "timestamp": ts_start,
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "idempotency_key": idem_key,
                "teacher_model": model,
                "dataset_id": dataset_id,
                "n_verified_rows": n_ver,
                "empty_array_pct": empty_pct,
                "tokens": stats["tokens"],
            },
        )


def pilot_adapt_estimate() -> None:
    train = read_jsonl(TRAIN)
    rows = stratified_pilot(train)
    PILOT.write_text("".join(json.dumps({"prompt": make_user_input(r)}, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    PILOT_KEYS.write_text("".join(json.dumps({k: r[k] for k in ("rfc_number", "pn", "bucket")}) + "\n" for r in rows), encoding="utf-8")
    load_dotenv(ROOT / ".env")
    import logging
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("adaption").setLevel(logging.WARNING)
    from adaption import Adaption

    client = Adaption(max_retries=6)
    blueprint = BLUEPRINT.read_text(encoding="utf-8")
    ts = datetime.now(timezone.utc).isoformat()
    dataset_id: str | None = None
    if CREDIT_LOG.exists():
        for e in json.loads(CREDIT_LOG.read_text(encoding="utf-8")):
            if e.get("kind") == "pilot_estimate" and e.get("dataset_id"):
                dataset_id = e["dataset_id"]
    if dataset_id is None:
        up = client.datasets.upload_file(str(PILOT))
        dataset_id = getattr(up, "dataset_id", None) or getattr(up, "id", None)
    payload = {
        "dataset_id": dataset_id,
        "column_mapping": {"prompt": "prompt"},
        "recipe_specification": {"recipes": {"prompt_rephrase": False, "deduplication": False, "reasoning_traces": False}},
        "brand_controls": {"length": "minimal", "blueprint": blueprint},
        "training_type": "instruction_dataset",
        "estimate": True,
        "job_specification": {"idempotency_key": "normspec-pilot-estimate-1"},
    }
    resp = client.datasets.adapt(**payload)
    print(json.dumps(dump(resp), indent=2, default=str))


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pilot", action="store_true")
    g.add_argument("--pilot-responses", action="store_true")
    g.add_argument("--full", action="store_true")
    ap.add_argument("--backend", choices=["responses", "adapt"], default="responses")
    ap.add_argument("--model", default="glm-5.3-flash")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--no-upload", action="store_true")
    args = ap.parse_args()

    if args.pilot:
        pilot_adapt_estimate()
    elif args.pilot_responses:
        pilot_responses(PILOT_MODELS, workers=min(args.workers, 10))
    elif args.full:
        if args.backend != "responses":
            sys.exit("Only --backend responses is approved at HUMAN GATE 1.")
        run_full_responses(model=args.model, workers=args.workers, upload=not args.no_upload)


if __name__ == "__main__":
    main()
