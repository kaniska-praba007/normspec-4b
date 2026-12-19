# RFCXML v3 Notes

Use these parsing rules when implementing `01_fetch_rfcxml.py`.

## Canonical v3 structure and row keys

For RFCXML v3 (RFC 7991 / RFC 7998), the prep tool inserts a document-unique `pn` attribute on sections and block-level elements such as `<t>` paragraphs. Examples include `section-3.2-1` and `p-...`. Key every extracted row by `(rfc_number, pn)`.

## Flatten inline XML tags

Paragraphs may contain inline elements such as `<xref>`, `<bcp14>`, `<em>`, `<tt>`, and `<strong>`. Use `"".join(t_elem.itertext())` and normalize whitespace rather than reading only `t_elem.text`. The latter silently truncates text at the first inline element, potentially dropping normative text such as `<bcp14>MUST</bcp14>`.

## Preserve section context and skip non-paragraph material

Before skipping `<boilerplate>` or extracting paragraphs, check the full XML document for the RFC 8174 string `"when, and only when, they appear in all capitals"`. This text usually appears in the "Requirements Language" section or front matter.

Capture the parent `<section>`'s `<name>` text as section context. Skip content in `<boilerplate>`, `<abstract>`, and `<back>`; the latter includes references and appendices with informative examples, unless those examples are explicitly flagged as hard negatives. Also skip `<artwork>` and `<sourcecode>` blocks.

## Keep related RFCs in the same split

Before splitting train and eval families, parse the `<obsoletes>` and `<updates>` child lists in `rfc-index.xml`. Use those relationships to prevent an updated or obsoleted sibling RFC from leaking across splits.
