"""Phase 4.1–4.2 — Launch AutoScientist Run 1 on Qwen/Qwen3.5-4B, poll safely, download checkpoint.

Guardrails:
- Checks for an active job on the same dataset_id before launching (never double-launches).
- Logs exact launch payload + run.id immediately to logs/runs_log.json.
- Treats succeeded, failed, cancelled, and eval_failed as terminal states.
- Supports --poll-only <run_id> to resume polling without creating a new run.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
RUNS_LOG = ROOT / "logs" / "runs_log.json"
ARTIFACT_TGZ = ROOT / "artifacts" / "best-checkpoint.tgz"
DEFAULT_DATASET_ID = "d3150a05-16dd-4108-b9ae-559973af6347"
SFT_FILE = ROOT / "data" / "processed" / "train_autoscientist.jsonl"
TERMINAL_STATES = {"succeeded", "failed", "cancelled", "eval_failed"}


def dump(obj: Any) -> Any:
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if isinstance(obj, dict):
        return obj
    return getattr(obj, "__dict__", repr(obj))


def append_log(entry: dict[str, Any]) -> None:
    data: list[Any] = json.loads(RUNS_LOG.read_text(encoding="utf-8")) if RUNS_LOG.exists() else []
    data.append(entry)
    RUNS_LOG.parent.mkdir(parents=True, exist_ok=True)
    RUNS_LOG.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def find_active_run(client: Any, dataset_id: str) -> dict[str, Any] | None:
    runs = client.autoscientist.list()
    items = getattr(runs, "data", None) or getattr(runs, "runs", None) or runs
    for r in items:
        d = dump(r)
        if not isinstance(d, dict):
            continue
        ds = d.get("dataset_id") or d.get("datasetId")
        st = str(d.get("status", "")).lower()
        if ds == dataset_id and st and st not in TERMINAL_STATES:
            return d
    return None


def ensure_ready_dataset(client: Any, dataset_id: str) -> str:
    st = dump(client.datasets.get_status(dataset_id))
    cur_status = str(st.get("status", "") if isinstance(st, dict) else "").lower()
    if cur_status == "ready":
        return dataset_id
    print(f"Dataset {dataset_id} status is '{cur_status}' (not ready). Uploading {SFT_FILE.name} with processing_mode='raw'...", flush=True)
    # Check if we already uploaded a passthrough dataset in runs_log.json
    if RUNS_LOG.exists():
        for e in json.loads(RUNS_LOG.read_text(encoding="utf-8")):
            if e.get("kind") == "passthrough_dataset_upload" and e.get("dataset_id"):
                pid = e["dataset_id"]
                pst = dump(client.datasets.get_status(pid))
                if str(pst.get("status", "") if isinstance(pst, dict) else "").lower() == "ready":
                    print(f"Reusing existing ready passthrough dataset: {pid}", flush=True)
                    return pid
    up = client.datasets.upload_file(
        str(SFT_FILE),
        name="normspec-4b-train-verified-raw",
        processing_mode="raw",
        column_mapping={"prompt": "prompt", "completion": "completion"},
    )
    new_id = str(getattr(up, "dataset_id", None) or getattr(up, "id", None) or "")
    assert new_id, f"Passthrough upload failed: {dump(up)}"
    print(f"Uploaded passthrough dataset: {new_id}; waiting for status='ready'...", flush=True)
    for _ in range(60):
        pst = dump(client.datasets.get_status(new_id))
        pstatus = str(pst.get("status", "") if isinstance(pst, dict) else "").lower()
        if pstatus == "ready":
            print(f"Passthrough dataset {new_id} is ready!", flush=True)
            break
        if pstatus in ("failed", "error"):
            raise RuntimeError(f"Passthrough dataset {new_id} failed: {pst}")
        time.sleep(2)
    append_log(
        {
            "kind": "passthrough_dataset_upload",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "dataset_id": new_id,
            "source_file": str(SFT_FILE),
            "processing_mode": "raw",
            "column_mapping": {"prompt": "prompt", "completion": "completion"},
            "original_visualize_dataset_id": dataset_id,
        }
    )
    return new_id


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-id", default=DEFAULT_DATASET_ID)
    ap.add_argument("--idempotency-key", default="normspec-run-1")
    ap.add_argument("--poll-only", default=None, help="Resume polling an existing run_id without launching")
    ap.add_argument("--poll-interval", type=int, default=60)
    ap.add_argument("--max-wait-hours", type=float, default=6.0)
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    from adaption import Adaption

    client = Adaption()
    if not args.poll_only:
        args.dataset_id = ensure_ready_dataset(client, args.dataset_id)
    payload = {
        "dataset_id": args.dataset_id,
        "model": "Qwen/Qwen3.5-4B",
        "training_method": "instruction",
        "max_iterations": 3,
        "augmentation_domain_rows": 0,
        "augmentation_general_rows": 0,
        "idempotency_key": args.idempotency_key,
    }

    run_id: str
    if args.poll_only:
        run_id = args.poll_only
        print(f"Resuming poll for existing run_id={run_id}", flush=True)
    else:
        active = find_active_run(client, args.dataset_id)
        if active:
            run_id = str(active.get("id") or active.get("run_id"))
            print(f"Active run already exists on dataset {args.dataset_id}: run_id={run_id} (status={active.get('status')}). Attaching without relaunching.", flush=True)
        else:
            print("Launching AutoScientist Run 1 with payload:", flush=True)
            print(json.dumps(payload, indent=2), flush=True)
            ts = datetime.now(timezone.utc).isoformat()
            run = client.autoscientist.create(**payload)
            run_d = dump(run)
            run_id = str(getattr(run, "id", None) or (run_d.get("id") if isinstance(run_d, dict) else ""))
            assert run_id, f"Missing run.id in response: {run_d}"
            append_log(
                {
                    "kind": "autoscientist_launch",
                    "timestamp": ts,
                    "run_id": run_id,
                    "idempotency_key": args.idempotency_key,
                    "payload": payload,
                    "initial_response": run_d,
                }
            )
            print(f"Launched! run_id={run_id} (logged to {RUNS_LOG})", flush=True)

    # Safe polling loop
    deadline = time.time() + args.max_wait_hours * 3600
    last_status = None
    while True:
        cur = client.autoscientist.get(run_id)
        cur_d = dump(cur)
        status = str(getattr(cur, "status", None) or (cur_d.get("status") if isinstance(cur_d, dict) else "")).lower()
        it = cur_d.get("current_iteration") if isinstance(cur_d, dict) else None
        if status != last_status:
            print(f"[{datetime.now(timezone.utc).strftime('%H:%M:%SZ')}] run_id={run_id} status={status} iter={it}", flush=True)
            last_status = status
        if status in TERMINAL_STATES:
            print(f"Terminal state reached: {status}", flush=True)
            print(json.dumps(cur_d, indent=2, default=str), flush=True)
            append_log(
                {
                    "kind": "autoscientist_terminal",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "run_id": run_id,
                    "status": status,
                    "final_response": cur_d,
                }
            )
            if status != "succeeded":
                sys.exit(f"AutoScientist run {run_id} ended with status={status}")
            break
        if time.time() >= deadline:
            print(f"Max wait reached; run {run_id} still {status}. Resume with --poll-only {run_id}", flush=True)
            sys.exit(0)
        time.sleep(args.poll_interval)

    # Download best checkpoint tarball
    ARTIFACT_TGZ.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading best checkpoint for {run_id} -> {ARTIFACT_TGZ} ...", flush=True)
    with client.autoscientist.with_streaming_response.download(run_id) as resp:
        resp.stream_to_file(str(ARTIFACT_TGZ))
    size_mb = ARTIFACT_TGZ.stat().st_size / (1024 * 1024)
    print(f"Downloaded {ARTIFACT_TGZ} ({size_mb:.2f} MB)", flush=True)
    append_log(
        {
            "kind": "autoscientist_download",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_id": run_id,
            "path": str(ARTIFACT_TGZ),
            "size_mb": round(size_mb, 2),
        }
    )


if __name__ == "__main__":
    main()
