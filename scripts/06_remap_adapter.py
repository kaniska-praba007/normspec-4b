"""Phase 5A.1 — Extract artifacts/best-checkpoint.tgz, inspect configs & keys, remap Qwen3.5 LoRA keys.

Remaps AutoScientist's Qwen3.5 VLM-wrapped prefix:
  base_model.model.model.language_model.layers.*  ->  base_model.model.model.layers.*
so PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-4B"), ...)
loads 100% of LoRA tensors cleanly with zero missing/unexpected keys.
"""
from __future__ import annotations

import argparse
import json
import shutil
import tarfile
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
TGZ_PATH = ROOT / "artifacts" / "best-checkpoint.tgz"
RAW_DIR = ROOT / "artifacts" / "raw_checkpoint"
OUT_DIR = ROOT / "artifacts" / "normspec-4b-lora"
REPORT_PATH = ROOT / "logs" / "remap_report.json"

OLD_PREFIX = "base_model.model.model.language_model.layers."
NEW_PREFIX = "base_model.model.model.layers."


def find_adapter_dir(root: Path) -> Path:
    hits = list(root.rglob("adapter_model.safetensors"))
    assert hits, f"No adapter_model.safetensors found under {root}"
    return hits[0].parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tgz", default=str(TGZ_PATH))
    ap.add_argument("--raw-dir", default=str(RAW_DIR))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()

    tgz = Path(args.tgz)
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    assert tgz.exists(), f"Missing {tgz}"

    if raw_dir.exists():
        shutil.rmtree(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    magic = tgz.read_bytes()[:4]
    if magic == b"\x28\xb5\x2f\xfd":
        import subprocess
        print("Detected zstd-compressed tar archive; extracting with system tar...", flush=True)
        subprocess.run(["tar", "-xf", str(tgz), "-C", str(raw_dir)], check=True)
    else:
        with tarfile.open(tgz, "r:*") as tf:
            tf.extractall(raw_dir)

    all_files = sorted(str(p.relative_to(raw_dir)) for p in raw_dir.rglob("*") if p.is_file())
    print("=== Extracted files ===")
    for f in all_files:
        p = raw_dir / f
        print(f"  {f} ({p.stat().st_size:,} bytes)")

    adapter_dir = find_adapter_dir(raw_dir)
    print(f"\nAdapter directory: {adapter_dir}")

    # Inspect key config files
    configs_summary: dict[str, Any] = {}
    for cfg_name in ("adapter_config.json", "trainer_state.json", "tokenizer_config.json", "chat_template.jinja"):
        cfg_path = adapter_dir / cfg_name
        if not cfg_path.exists():
            # Also search raw_dir
            found = list(raw_dir.rglob(cfg_name))
            cfg_path = found[0] if found else cfg_path
        if cfg_path.exists():
            print(f"\n=== {cfg_name} ===")
            raw_txt = cfg_path.read_text(encoding="utf-8")
            if cfg_name.endswith(".json"):
                d = json.loads(raw_txt)
                if cfg_name == "tokenizer_config.json":
                    # Print concise summary focusing on chat_template & thinking tokens
                    sub = {
                        k: (v if k != "chat_template" else f"<{len(str(v))} chars; enable_thinking in template: {'enable_thinking' in str(v)}>")
                        for k, v in d.items()
                        if k in ("model_max_length", "eos_token", "pad_token", "bos_token", "chat_template", "tokenizer_class")
                    }
                    print(json.dumps(sub, indent=2, default=str))
                    if "chat_template" in d:
                        ct = str(d["chat_template"])
                        print("  chat_template snippet (first 300 chars):", repr(ct[:300]))
                    configs_summary[cfg_name] = sub
                elif cfg_name == "trainer_state.json":
                    sub = {k: d.get(k) for k in ("epoch", "global_step", "max_steps", "best_metric", "train_batch_size") if k in d}
                    if "log_history" in d:
                        sub["log_history_tail"] = d["log_history"][-3:]
                    print(json.dumps(sub, indent=2, default=str))
                    configs_summary[cfg_name] = sub
                else:
                    print(json.dumps(d, indent=2, default=str))
                    configs_summary[cfg_name] = d
            else:
                print(f"  <{len(raw_txt)} chars; enable_thinking in template: {'enable_thinking' in raw_txt}>")
                print("  snippet:", repr(raw_txt[:300]))
                configs_summary[cfg_name] = {"chars": len(raw_txt), "has_enable_thinking": "enable_thinking" in raw_txt}

    # Inspect & remap adapter_model.safetensors
    st_path = adapter_dir / "adapter_model.safetensors"
    tensors = load_file(str(st_path))
    keys = list(tensors.keys())
    print(f"\n=== adapter_model.safetensors ({len(keys)} tensors) ===")
    print("First 10 keys:")
    for k in keys[:10]:
        print(f"  {k}  shape={tuple(tensors[k].shape)} dtype={tensors[k].dtype}")
    print("Last 5 keys:")
    for k in keys[-5:]:
        print(f"  {k}  shape={tuple(tensors[k].shape)} dtype={tensors[k].dtype}")

    remapped: dict[str, torch.Tensor] = {}
    n_remapped = 0
    n_unchanged = 0
    zero_lora_a = 0
    zero_lora_b = 0
    nan_count = 0
    inf_count = 0
    l2_norms: list[float] = []

    for k, v in tensors.items():
        if torch.isnan(v).any():
            nan_count += 1
        if torch.isinf(v).any():
            inf_count += 1
        norm = float(v.float().norm().item())
        l2_norms.append(norm)
        if norm == 0.0:
            if "lora_A" in k:
                zero_lora_a += 1
            elif "lora_B" in k:
                zero_lora_b += 1

        if k.startswith(OLD_PREFIX):
            nk = NEW_PREFIX + k[len(OLD_PREFIX) :]
            n_remapped += 1
        elif ".language_model." in k:
            nk = k.replace(".language_model.", ".")
            n_remapped += 1
        else:
            nk = k
            n_unchanged += 1
        assert nk not in remapped, f"Duplicate remapped key: {nk}"
        remapped[nk] = v

    assert nan_count == 0, f"Found {nan_count} NaN tensors!"
    assert inf_count == 0, f"Found {inf_count} Inf tensors!"
    assert zero_lora_a == 0 and zero_lora_b == 0, f"Found all-zero LoRA tensors: lora_A={zero_lora_a}, lora_B={zero_lora_b}"

    # Save clean adapter directory
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for item in adapter_dir.iterdir():
        if item.is_file() and item.name != "adapter_model.safetensors":
            if item.name == "adapter_config.json":
                cfg = json.loads(item.read_text(encoding="utf-8"))
                cfg["base_model_name_or_path"] = "Qwen/Qwen3.5-4B"
                cfg["exclude_modules"] = None
                (out_dir / item.name).write_text(json.dumps(cfg, indent=2), encoding="utf-8")
            else:
                shutil.copy2(item, out_dir / item.name)
    save_file(remapped, str(out_dir / "adapter_model.safetensors"))

    new_keys = list(remapped.keys())
    report = {
        "source_tgz": str(tgz),
        "adapter_dir_in_tgz": str(adapter_dir.relative_to(raw_dir)),
        "output_dir": str(out_dir),
        "total_tensors": len(keys),
        "remapped_count": n_remapped,
        "unchanged_count": n_unchanged,
        "old_prefix": OLD_PREFIX,
        "new_prefix": NEW_PREFIX,
        "sample_before": keys[:5],
        "sample_after": new_keys[:5],
        "sample_tail_after": new_keys[-3:],
        "nan_tensors": nan_count,
        "inf_tensors": inf_count,
        "all_zero_lora_A": zero_lora_a,
        "all_zero_lora_B": zero_lora_b,
        "min_l2_norm": round(min(l2_norms), 6),
        "max_l2_norm": round(max(l2_norms), 6),
        "configs": configs_summary,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\n=== Remap complete ===")
    print(f"Remapped {n_remapped}/{len(keys)} keys ({n_unchanged} unchanged). Zero NaN/Inf/all-zero tensors.")
    print(f"L2 norms range: [{min(l2_norms):.6f}, {max(l2_norms):.6f}]")
    print(f"Saved clean adapter to {out_dir} and report to {REPORT_PATH}")


if __name__ == "__main__":
    main()
