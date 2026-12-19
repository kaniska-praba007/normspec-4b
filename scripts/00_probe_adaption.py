"""Phase 0.5 — ZERO-CREDIT probe: list AutoScientist models, save Qwen/Qwen3.5-4B metadata."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

TARGET = "Qwen/Qwen3.5-4B"
ROOT = Path(__file__).resolve().parents[1]


def to_dict(obj: Any) -> Any:
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if isinstance(obj, dict):
        return obj
    return getattr(obj, "__dict__", {"repr": repr(obj)})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "logs" / "model_probe.json"))
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    from adaption import Adaption  # imported after dotenv so the key is available

    client = Adaption()
    models = client.autoscientist.list_models()  # free metadata call
    items = getattr(models, "data", None) or getattr(models, "models", None) or models
    items = [to_dict(m) for m in items]
    assert items, "list_models() returned nothing"

    def mid(m: dict[str, Any]) -> str:
        return str(m.get("id") or m.get("model") or m.get("name") or "")

    match = [m for m in items if mid(m) == TARGET]
    print(f"{len(items)} models listed; IDs: {[mid(m) for m in items]}")
    assert match, f"{TARGET} NOT found in list_models()"
    print(json.dumps(match[0], indent=2, default=str))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"target": TARGET, "metadata": match[0], "all_models": items}, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"saved {out}")


if __name__ == "__main__":
    main()
