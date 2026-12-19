"""Phase 6.2 & 6.4 — Build TLP 5.0-safe release packages & publish Model/Adapter/Dataset Cards to Hugging Face.

Safety invariants:
- NEVER overwrites model.safetensors or adapter_model.safetensors on pkaniska3000/normspec-4b(-lora).
- Cleans up any temporary eval_runs/ directory on the HF model repos if present.
- Strips verbatim RFC paragraph `text` from release/normspec-rfc-eval/gold_labels.jsonl and smoke-tests
  `fetch_eval_text.py` hydration (124/124 rows) before uploading `pkaniska3000/normspec-rfc-eval`.
- Verifies unauthenticated HTTP 200 on all 3 public HF URLs.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import tempfile
from pathlib import Path

import requests
from dotenv import load_dotenv
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
REL = ROOT / "release"

HF_MODEL_REPO = "pkaniska3000/normspec-4b"
HF_LORA_REPO = "pkaniska3000/normspec-4b-lora"
HF_EVAL_REPO = "pkaniska3000/normspec-rfc-eval"

MODEL_YAML = """---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
library_name: transformers
pipeline_tag: text-generation
language:
  - en
datasets:
  - pkaniska3000/normspec-rfc-eval
tags:
  - ietf
  - rfc
  - rfc2119
  - rfc8174
  - bcp14
  - information-extraction
  - json
  - qwen3.5
  - adaption
  - autoscientist
---

"""

LORA_YAML_AND_HEADER = """---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
library_name: peft
pipeline_tag: text-generation
language:
  - en
datasets:
  - pkaniska3000/normspec-rfc-eval
tags:
  - lora
  - peft
  - ietf
  - rfc
  - rfc2119
  - rfc8174
  - information-extraction
  - qwen3.5
  - adaption
  - autoscientist
---

# NormSpec-4B-LoRA: Remapped PEFT LoRA Adapter for `Qwen/Qwen3.5-4B`

This repository provides the **clean, key-remapped PEFT LoRA adapter** (`r=16, lora_alpha=32`) produced by **Adaption AutoScientist** Run `a8ec5bd9-16fb-4a8c-ad71-25d03dc71791` for extracting structured RFC 2119 / RFC 8174 normative requirements as strict verbatim JSON.

- **Live Adaption Interface:** [`normspec-4b.adaptionlabs.app`](https://normspec-4b.adaptionlabs.app)
- **Merged Standalone Weights:** [`pkaniska3000/normspec-4b`](https://huggingface.co/pkaniska3000/normspec-4b)
- **Kaggle Model Mirror (Remapped LoRA):** [`kaniskapraba007/normspec-4b`](https://www.kaggle.com/models/kaniskapraba007/normspec-4b)
- **Held-Out Evaluation Benchmark:** [`pkaniska3000/normspec-rfc-eval`](https://huggingface.co/datasets/pkaniska3000/normspec-rfc-eval)
- **GitHub Repository:** [`kaniska-praba007/normspec-4b`](https://github.com/kaniska-praba007/normspec-4b)

## Qwen3.5 VLM-Prefix Key Remapping Applied (`256 / 256` Tensors)

AutoScientist exports Qwen3.5 LoRA checkpoints from its VLM wrapper with `base_model.model.model.language_model.layers.*` tensor prefixes and `togethercomputer/Qwen3.5-4B` in `adapter_config.json`. All **256/256** LoRA tensors in this repository have already been remapped to standard `base_model.model.model.layers.*` (`base_model_name_or_path: "Qwen/Qwen3.5-4B"`), verified with zero missing/unexpected keys, non-zero weight diff against base `Qwen/Qwen3.5-4B`, and **20/20 exact greedy output parity** against the merged model.

## Loading with `peft` (`enable_thinking=False`)

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "Qwen/Qwen3.5-4B"
lora_id = "pkaniska3000/normspec-4b-lora"

tok = AutoTokenizer.from_pretrained(base_id)
base = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.float16, device_map="auto")
model = PeftModel.from_pretrained(base, lora_id).eval()
```

---

"""


def build_release_dirs() -> None:
    root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
    dataset_card = (ROOT / "DATASET_CARD.md").read_text(encoding="utf-8")

    # 1. release/normspec-4b/README.md
    m_dir = REL / "normspec-4b"
    m_dir.mkdir(parents=True, exist_ok=True)
    (m_dir / "README.md").write_text(MODEL_YAML + root_readme, encoding="utf-8")

    # 2. release/normspec-4b-lora/README.md
    l_dir = REL / "normspec-4b-lora"
    l_dir.mkdir(parents=True, exist_ok=True)
    # Strip top title line of root_readme when appending below LoRA header
    body_lines = root_readme.splitlines()
    body_tail = "\n".join(body_lines[1:]).lstrip()
    (l_dir / "README.md").write_text(LORA_YAML_AND_HEADER + body_tail + "\n", encoding="utf-8")

    # 3. release/normspec-rfc-eval/ (TLP 5.0-safe: strip `text` from gold_labels.jsonl)
    e_dir = REL / "normspec-rfc-eval"
    if e_dir.exists():
        shutil.rmtree(e_dir)
    e_dir.mkdir(parents=True, exist_ok=True)
    (e_dir / "README.md").write_text(dataset_card, encoding="utf-8")

    gold_src = ROOT / "eval" / "gold_labels.jsonl"
    stripped_rows = []
    for line in gold_src.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        assert "text" in r, "Expected local gold_labels.jsonl to have text"
        stripped_rows.append(
            {
                "rfc_number": r["rfc_number"],
                "pn": r["pn"],
                "section_title": r["section_title"],
                "bucket": r["bucket"],
                "split": r["split"],
                "completion": r["completion"],
            }
        )
    assert len(stripped_rows) == 124, f"Expected 124 rows, got {len(stripped_rows)}"
    (e_dir / "gold_labels.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in stripped_rows),
        encoding="utf-8",
    )

    shutil.copy2(ROOT / "scripts" / "fetch_eval_text.py", e_dir / "fetch_eval_text.py")
    shutil.copy2(ROOT / "data" / "processed" / "decontamination_report.json", e_dir / "decontamination_report.json")
    shutil.copy2(ROOT / "docs" / "ANNOTATION_GUIDELINES.md", e_dir / "ANNOTATION_GUIDELINES.md")
    shutil.copy2(ROOT / "eval" / "RESULTS.md", e_dir / "RESULTS.md")
    shutil.copy2(ROOT / "eval" / "ERROR_TAXONOMY.md", e_dir / "ERROR_TAXONOMY.md")
    shutil.copy2(ROOT / "eval" / "IAA.md", e_dir / "IAA.md")
    fig_src = ROOT / "docs" / "figures"
    if fig_src.exists():
        shutil.copytree(fig_src, e_dir / "figures", dirs_exist_ok=True)

    # Smoke-test fetch_eval_text.py hydration against cached raw_xml
    spec = importlib.util.spec_from_file_location("fetch_eval", e_dir / "fetch_eval_text.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with tempfile.TemporaryDirectory() as td:
        out_tmp = Path(td) / "hydrated.jsonl"
        n = mod.hydrate_gold_labels(e_dir / "gold_labels.jsonl", out_tmp, cache_dir=ROOT / "data" / "raw_xml")
        assert n == 124, f"Hydration smoke test returned {n} != 124"
    print(f"Built release packages under {REL} (TLP 5.0 hydration smoke test: 124/124 verified).")


def publish_to_hf() -> None:
    load_dotenv(ROOT / ".env")
    token = os.getenv("HF_TOKEN")
    assert token, "Missing HF_TOKEN in .env"
    api = HfApi(token=token)

    # 1. Upload README.md ONLY to model & LoRA repos (never touch weights), and clean up eval_runs/ if present
    for repo_id, readme_path in [
        (HF_MODEL_REPO, REL / "normspec-4b" / "README.md"),
        (HF_LORA_REPO, REL / "normspec-4b-lora" / "README.md"),
    ]:
        files = api.list_repo_files(repo_id=repo_id, repo_type="model")
        eval_run_files = [f for f in files if f.startswith("eval_runs/")]
        for ef in eval_run_files:
            api.delete_file(path_in_repo=ef, repo_id=repo_id, repo_type="model", commit_message=f"Clean up {ef}")
            print(f"Deleted temporary {ef} from {repo_id}")
        api.upload_file(
            path_or_fileobj=str(readme_path),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Publish verified Phase 6 Model Card with 4-system results & paired bootstrap CIs",
        )
        print(f"Updated README.md on https://huggingface.co/{repo_id}")

    # 2. Create & upload dataset repo pkaniska3000/normspec-rfc-eval
    api.create_repo(repo_id=HF_EVAL_REPO, repo_type="dataset", private=False, exist_ok=True)
    api.upload_folder(
        folder_path=str(REL / "normspec-rfc-eval"),
        repo_id=HF_EVAL_REPO,
        repo_type="dataset",
        commit_message="Publish TLP 5.0-compliant NormSpec-RFC-Eval benchmark, guidelines, results & taxonomy",
    )
    print(f"Published dataset https://huggingface.co/datasets/{HF_EVAL_REPO}")

    # 3. Verify unauthenticated public HTTP 200 on all 3 URLs
    urls = [
        f"https://huggingface.co/{HF_MODEL_REPO}",
        f"https://huggingface.co/{HF_LORA_REPO}",
        f"https://huggingface.co/datasets/{HF_EVAL_REPO}",
    ]
    print("\n=== Public HTTP 200 Verification (unauthenticated) ===")
    for u in urls:
        r = requests.get(u, timeout=30)
        print(f"  {u} -> HTTP {r.status_code}")
        assert r.status_code == 200, f"Public URL {u} returned HTTP {r.status_code}!"


def strip_yaml_frontmatter(md: str) -> str:
    if md.startswith("---\n"):
        end = md.find("\n---\n", 4)
        if end != -1:
            return md[end + 5 :].lstrip()
    return md


def publish_to_kaggle(metadata_only: bool = False) -> str:
    load_dotenv(ROOT / ".env")
    username = os.getenv("KAGGLE_USERNAME")
    key = os.getenv("KAGGLE_KEY")
    assert username and key, "Missing KAGGLE_USERNAME or KAGGLE_KEY in .env"
    os.environ["KAGGLE_USERNAME"] = username
    os.environ["KAGGLE_KEY"] = key

    import kagglehub
    from google.protobuf.field_mask_pb2 import FieldMask
    from kagglehub.clients import build_kaggle_client
    from kagglehub.exceptions import KaggleApiHTTPError, handle_call, handle_mutate_call
    from kagglesdk.models.types.model_api_service import (
        ApiCreateModelRequest,
        ApiGetModelRequest,
        ApiUpdateModelRequest,
    )

    slug = "normspec-4b"
    title = "NormSpec-4B: RFC 2119/8174 JSON Extractor"
    subtitle = "Apache-2.0 Qwen3.5-4B LoRA adapter (full merged weights on Hugging Face)"
    desc_md = strip_yaml_frontmatter((REL / "normspec-4b-lora" / "README.md").read_text(encoding="utf-8"))
    prov = (
        "Fine-tuned from Qwen/Qwen3.5-4B (Apache-2.0) via Adaption AutoScientist on 1,551 deterministically verified "
        "IETF RFCXML v3 rows (<20% per-RFC TLP 5.0 cap). Full merged weights: https://huggingface.co/pkaniska3000/normspec-4b"
    )

    # Copy clean README into artifacts/normspec-4b-lora/README.md before upload
    lora_dir = ROOT / "artifacts" / "normspec-4b-lora"
    assert (lora_dir / "adapter_model.safetensors").exists(), f"Missing {lora_dir / 'adapter_model.safetensors'}"
    (lora_dir / "README.md").write_text((REL / "normspec-4b-lora" / "README.md").read_text(encoding="utf-8"), encoding="utf-8")

    # 1. Create top-level Kaggle Model as PUBLIC (is_private=False) if missing
    with build_kaggle_client() as api_client:
        exists = False
        try:
            gr = ApiGetModelRequest()
            gr.owner_slug = username
            gr.model_slug = slug
            handle_call(lambda: api_client.models.model_api_client.get_model(gr))
            exists = True
        except KaggleApiHTTPError:
            exists = False

        if not exists:
            cr = ApiCreateModelRequest()
            cr.owner_slug = username
            cr.slug = slug
            cr.title = title
            cr.subtitle = subtitle
            cr.is_private = False
            cr.description = desc_md
            cr.provenance_sources = prov
            handle_mutate_call(lambda: api_client.models.model_api_client.create_model(cr))
            print(f"Created PUBLIC Kaggle Model {username}/{slug}")

    if not metadata_only:
        # 2. Upload LoRA variation files under transformers/lora
        handle = f"{username}/{slug}/transformers/lora"
        print(f"Uploading {lora_dir} -> Kaggle Model {handle} ...")
        kagglehub.model_upload(
            handle=handle,
            local_model_dir=str(lora_dir),
            license_name="Apache 2.0",
            version_notes="Phase 6 verified release: 256/256 remapped Qwen3.5 LoRA adapter + Model Card",
        )

    # 3. Explicitly enforce PUBLIC visibility + full description via ApiUpdateModelRequest
    with build_kaggle_client() as api_client:
        ur = ApiUpdateModelRequest()
        ur.owner_slug = username
        ur.model_slug = slug
        ur.title = title
        ur.subtitle = subtitle
        ur.is_private = False
        ur.description = desc_md
        ur.provenance_sources = prov
        ur.update_mask = FieldMask(paths=["title", "subtitle", "is_private", "description", "provenance_sources"])
        handle_mutate_call(lambda: api_client.models.model_api_client.update_model(ur))
        print(f"Verified PUBLIC visibility & description on https://www.kaggle.com/models/{username}/{slug}")

    kaggle_url = f"https://www.kaggle.com/models/{username}/{slug}"
    rk = requests.get(kaggle_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    print(f"  {kaggle_url} (unauthenticated) -> HTTP {rk.status_code}")
    assert rk.status_code == 200, f"Kaggle URL {kaggle_url} returned HTTP {rk.status_code}!"
    return kaggle_url


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="Build release directories locally without pushing")
    ap.add_argument("--kaggle-only", action="store_true", help="Only build & push Kaggle Model")
    ap.add_argument("--hf-readme-only", action="store_true", help="Only update README.md files on HF")
    ap.add_argument("--cards-only", action="store_true", help="Update Kaggle description + HF READMEs without re-uploading weights")
    args = ap.parse_args()

    build_release_dirs()
    if args.dry_run:
        return
    if args.cards_only:
        publish_to_kaggle(metadata_only=True)
        publish_to_hf()
    elif args.kaggle_only:
        publish_to_kaggle()
    elif args.hf_readme_only:
        publish_to_hf()
    else:
        publish_to_kaggle()
        publish_to_hf()


if __name__ == "__main__":
    main()
