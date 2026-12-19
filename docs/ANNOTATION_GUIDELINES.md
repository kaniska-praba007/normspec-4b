# NormSpec-4B Annotation Guidelines

These rules govern BOTH the gold set (LLM-annotated, human-audited; see `eval/IAA.md`) and the synthetic teacher. The block between the
`SPAN RULES` markers is copied **verbatim** into `docs/BLUEPRINT.md` (checked by `scripts/02_verify_labels.py --selftest`).

<!-- BEGIN SPAN RULES -->
## Task
Given ONE paragraph of an IETF RFC (and its section title for context), extract every RFC 2119/8174
normative requirement that is expressed with an UPPERCASE keyword.

## Output format
- Output a raw JSON array ONLY. No markdown fences, no commentary, no keys other than those below.
- If the paragraph has zero uppercase RFC 8174 normative requirements, output exactly `[]`.
- Each array element is an object with exactly these keys, in this order: `quote`, `modality`, `actor`, `condition`, `action`.

## Granularity
- Emit ONE object per distinct normative clause. If one sentence contains two uppercase modalities, emit two objects.

## Field rules
1. `quote`: the shortest contiguous VERBATIM clause or sentence fragment that contains the uppercase keyword, its actor (if stated), and its action, and the condition when the condition is inside that same clause. Do not include the sentence-final period. For a compound sentence with a shared actor, the quote of the second clause runs from the shared actor through the second action.
2. `modality`: the exact uppercase keyword, one of `MUST`, `MUST NOT`, `REQUIRED`, `SHALL`, `SHALL NOT`, `SHOULD`, `SHOULD NOT`, `RECOMMENDED`, `NOT RECOMMENDED`, `MAY`, `OPTIONAL`. Always prefer the two-word forms (`MUST NOT`, `SHALL NOT`, `SHOULD NOT`, `NOT RECOMMENDED`) over the single-word forms when the text contains them.
3. `actor`: the verbatim subject noun phrase that performs the action (e.g. "a client", "the server"). Use `null` when the actor is omitted or the clause is passive (e.g. "An error MUST be returned" has `actor: null`).
4. `condition`: the verbatim triggering clause or phrase (e.g. "If the signature is invalid", "when using TLS 1.3"). It may come from a different sentence of the same paragraph. Use `null` if the requirement is unconditional.
5. `action`: the verbatim verb phrase that is required, forbidden or permitted. It starts IMMEDIATELY AFTER the modality keyword and must NOT contain the modality keyword. It ends before the sentence-final period.
6. Every non-null `quote`, `actor`, `condition` and `action` must be an exact verbatim substring of the paragraph (whitespace differences ignored). Never paraphrase, correct, reorder or add words. `action` must be a substring of `quote`.

## Abstain (`[]`) on
- lowercase "must", "should", "may", "required", "recommended", "optional" and similar prose;
- BCP 14 / RFC 2119 / RFC 8174 boilerplate (the "key words ... are to be interpreted as described in BCP 14" paragraph);
- informative examples, definitions of terms, and descriptive prose with no uppercase keyword;
- an uppercase keyword that is only being mentioned or quoted, not used to impose a requirement.

## Few-shot examples

### Example 1 — simple unconditional MUST
Paragraph:
A server MUST send a SETTINGS frame at the start of a connection.
Output:
[{"quote":"A server MUST send a SETTINGS frame at the start of a connection","modality":"MUST","actor":"A server","condition":null,"action":"send a SETTINGS frame at the start of a connection"}]

### Example 2 — MUST NOT with an If condition
Paragraph:
If the signature is invalid, the recipient MUST NOT process the message further.
Output:
[{"quote":"If the signature is invalid, the recipient MUST NOT process the message further","modality":"MUST NOT","actor":"the recipient","condition":"If the signature is invalid","action":"process the message further"}]

### Example 3 — passive voice, actor is null
Paragraph:
When a request cannot be parsed, an error MUST be returned to the client.
Output:
[{"quote":"When a request cannot be parsed, an error MUST be returned to the client","modality":"MUST","actor":null,"condition":"When a request cannot be parsed","action":"be returned to the client"}]

### Example 4 — compound sentence, two objects
Paragraph:
An endpoint MUST validate the token and SHOULD log any failure.
Output:
[{"quote":"An endpoint MUST validate the token","modality":"MUST","actor":"An endpoint","condition":null,"action":"validate the token"},{"quote":"An endpoint MUST validate the token and SHOULD log any failure","modality":"SHOULD","actor":"An endpoint","condition":null,"action":"log any failure"}]

### Example 5 — lowercase hard negative
Paragraph:
A client may retry the request, and it should wait before doing so.
Output:
[]
<!-- END SPAN RULES -->

## Gold-labeling notes
- Label `eval/eval_unlabeled.jsonl` into `eval/gold_labels.jsonl`, keyed by `(rfc_number, pn)`. (Actual provenance: LLM-annotated with 13 borderline rows human-audited — see `eval/IAA.md`.)
- Never use `qwen3.5-397b` or `gemma-4-31b-it` to draft gold labels.
- Run `scripts/02_verify_labels.py` over gold labels too, so gold and teacher obey the same hygiene gate.
