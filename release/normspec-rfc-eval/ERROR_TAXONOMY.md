# NormSpec-4B Error Taxonomy (10 Representative Cases)

Across the 120 held-out eval paragraphs, `NormSpec-4B` achieved **100.0% raw JSON validity** (0 JSON syntax errors) and **96.6 Clause F1** (`91/120` paragraphs exact-clean across all fields; `29/120` imperfect). Below are 10 concrete failure cases spanning all 5 observed error categories (`condition_error`: 9, `passive_actor`: 8, `span_boundary`: 6, `missed_clause`: 3, `hard_neg_fp`: 3; `invalid_json`: 0).

---

## 1. Lowercase Hard-Negative False Positives (`hard_neg_fp`, 3 total — 6.7% FPR)

### Case 1 — `(RFC 9000, section-21.8-2)`
- **Gold:** `[]`
- **Pred:** `[{"quote": "On receiving a higher-numbered stream ID, a receiver is required to open all intervening streams of the same type", "modality": "REQUIRED", "actor": "a receiver", "condition": "On receiving a higher-numbered stream ID", "action": "to open all intervening streams of the same type"}]`
- **Diagnosis:** Triggered on lowercase `"is required to"` (RFC 8174 trap) and promoted it to uppercase `"REQUIRED"`.

### Case 2 — `(RFC 9449, section-7-3)`
- **Gold:** `[]`
- **Pred:** `[{"quote": "The resource server is required to calculate the hash of the token value presented and verify that it is the same as the hash value in the ath field as described in", "modality": "REQUIRED", "actor": "The resource server", "condition": null, "action": "to calculate ..."}]`
- **Diagnosis:** Same failure mode as Case 1 — lowercase `"is required to"` misclassified as uppercase `"REQUIRED"`.

### Case 3 — `(RFC 9421, section-7.5.3-3)`
- **Gold:** `[]`
- **Pred:** `[{"quote": "implementations should use fully compliant and trusted parsers for all Structured Field processing", "modality": "SHOULD", "actor": "implementations", "condition": null, "action": "use fully compliant and trusted parsers for all Structured Field processing"}]`
- **Diagnosis:** Triggered on lowercase `"should"` in a security-advice sentence and emitted `"SHOULD"`.

---

## 2. Passive-Voice Subject Placed in `actor` (`passive_actor`, 8 total)

### Case 4 — `(RFC 9000, section-14.2-3)`
- **Gold:** `[{"quote": "All QUIC packets that are not sent in a PMTU probe SHOULD be sized to fit within the maximum datagram size to avoid the datagram being fragmented or dropped", "modality": "SHOULD", "actor": null, "condition": null, "action": "be sized to fit within ..."}]`
- **Pred:** `[{"quote": "All QUIC packets that are not sent in a PMTU probe SHOULD be sized ...", "modality": "SHOULD", "actor": "All QUIC packets that are not sent in a PMTU probe", "condition": null, "action": "be sized to fit within ..."}]`
- **Diagnosis:** Extracted the grammatical patient (`"All QUIC packets..."`) as `actor` instead of `null` on a passive `"SHOULD be sized"` clause.

### Case 5 — `(RFC 9000, section-13.2.6-2)`
- **Gold:** `[{"quote": "Packets that a client sends with 0-RTT packet protection MUST be acknowledged by the server in packets protected by 1-RTT keys", "modality": "MUST", "actor": null, "condition": null, "action": "be acknowledged by the server in packets protected by 1-RTT keys"}]`
- **Pred:** `[{"quote": "...", "modality": "MUST", "actor": "Packets that a client sends with 0-RTT packet protection", "condition": null, "action": "be acknowledged by the server in packets protected by 1-RTT keys"}]`
- **Diagnosis:** Passive `"MUST be acknowledged by the server"` had the patient NP placed in `actor` instead of `null`.

---

## 3. Condition Over-Extraction / Modifier Ambiguity (`condition_error`, 9 total)

### Case 6 — `(RFC 9110, section-6.2-5)`
- **Gold:** `condition: null` (quote: `"A client SHOULD send a request version equal to ... supported by the server, if this is known"`)
- **Pred:** `condition: "if this is known"`
- **Diagnosis:** Over-extracted a trailing parenthetical qualifier (`"if this is known"`) as a triggering condition where gold treated the clause as unconditional.

### Case 7 — `(RFC 9110, section-13.1.5-6)`
- **Gold:** `condition: null` (quote: `"A client MUST NOT generate an If-Range header field in a request that does not contain a Range header field"`)
- **Pred:** `condition: "in a request that does not contain a Range header field"`
- **Diagnosis:** Extracted a trailing prepositional scope modifier (`"in a request that..."`) as `condition`, reflecting genuine boundary ambiguity between scope and condition.

---

## 4. Missed Clause in Multi-Sentence Paragraphs (`missed_clause`, 3 total)

### Case 8 — `(RFC 9110, section-4.2.3-7)`
- **Gold:** 2 clauses — `"MAY perform normalization"` and `"SHOULD NOT be identified by HTTP URIs that are equivalent after normalization..."`
- **Pred:** 1 clause — emitted only the first `"MAY"` clause and dropped the second sentence's `"SHOULD NOT"` passive clause.
- **Diagnosis:** Stopped after extracting the first sentence's requirement in a 2-sentence normative paragraph.

### Case 9 — `(RFC 9449, section-8-3)`
- **Gold:** 2 clauses — `"An authorization server MAY supply a nonce value..."` and `"Nonce values MUST be unpredictable"`
- **Pred:** 1 clause — emitted only `"Nonce values MUST be unpredictable"` and missed the opening `"MAY"` clause.
- **Diagnosis:** Dropped an earlier `"MAY"` clause in a longer paragraph containing a later `"MUST"` sentence.

---

## 5. Trailing Appositive / Clause Span Boundary Drift (`span_boundary`, 6 total)

### Case 10 — `(RFC 9110, section-9.3.6-4)`
- **Gold:** `action: "reject a CONNECT request that targets an empty or invalid port number, typically by responding with a 400 (Bad Request) status code"`
- **Pred:** `action: "reject a CONNECT request that targets an empty or invalid port number"`
- **Diagnosis:** Truncated the trailing `"typically by responding with..."` implementation-hint clause from `quote` and `action` (still verbatim and semantically accurate, but loses strict token recall on the tail).
