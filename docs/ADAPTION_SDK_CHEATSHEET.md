# Adaption SDK Cheatsheet

## SDK and authentication

- Install the Python SDK with `pip install adaption`.
- Python 3.9+ is required. Use SDK version `0.16.0+` for the Responses API.
- `Adaption()` automatically reads `ADAPTION_API_KEY` (a `pt_live_...` key) from `.env`.
- Set `ADAPTION_LOG=info` or `ADAPTION_LOG=debug` for verbose HTTP logs.

## Uploading local files

Use `client.datasets.upload_file("file.jsonl")` to create the dataset, upload the file to S3, and complete the upload in one call. The helper supports `.csv`, `.json`, `.jsonl`, and `.parquet`.

If you bypass `datasets.adapt` and send a pre-verified dataset directly to AutoScientist, upload a file that already has `prompt` and `completion` columns.

## Running AutoScientist

Inspect eligible model IDs before submitting a run:

```python
models = client.autoscientist.list_models()

run = client.autoscientist.create(
    dataset_id=dataset_id,
    model="Qwen/Qwen3.5-4B",
    training_method="instruction",
    max_iterations=3,
    augmentation_domain_rows=0,
    augmentation_general_rows=0,
    idempotency_key="normspec-run-1",
)
run = client.autoscientist.wait_for_completion(run.id)
```

`idempotency_key` prevents duplicate billing while a run is in progress. It resets when the run reaches a terminal state: `succeeded`, `failed`, or `cancelled`.

## Downloading the best checkpoint

Download the best checkpoint tarball after the run:

```python
with client.autoscientist.with_streaming_response.download(run.id) as resp:
    resp.stream_to_file("best-checkpoint.tgz")
```

## Hosted Responses API

Use the hosted Responses API as a fallback teacher or for a large-model baseline:

```python
resp = client.responses.create(
    model="qwen3.5-397b",
    instructions="...",
    input="...",
)
print(resp.output_text)
```

## Operational gotchas

- **Log every launch config locally.** A finished AutoScientist run's augmentation counts cannot be retrieved from the API later. Write the exact request payload to `runs_log.json` when submitting.
- **Preserve TLP 5.0 compliance.** Always pass `prompt_rephrase=False` when calling `datasets.adapt`.
- **Do not launch twice on a busy dataset.** Submitting a second run for a dataset with an active job can return the existing job with HTTP 201 instead of an error.
- **Treat `eval_failed` as terminal.** Do not treat it as in-flight in polling loops; otherwise, polling can stall against the five-concurrent-fine-tunes cap.
- **Internal win rate is not task accuracy.** AutoScientist's on-dataset win rate can move opposite to held-out performance. Select checkpoints using the external 120-item scorer.
- **Kaggle upload credentials differ from newer tokens.** Model and dataset uploads require the legacy 32-character `KAGGLE_KEY` from `kaggle.json`. Newer `KGAT_`-prefixed tokens are read-only and return `401` on upload.
