# ArtCog follow-up — actual pinned Lean source audit

25 December 2026. Audit only, not a proof or approval gate. Fifteen explicitly
reviewed theorem statements from Promotion.lean, Holdout.lean and Dimensions.lean
were matched against the actual source on stage d8ac98baa1243d2136beac15511a3f0af7a6f871.
Exact Git blob hashes checked on download. The checker independently pins each
complete file and the lean-toolchain file (SHA-256); any drift requires review,
even if all reviewed declaration texts match. Unpinned candidate text matches
are diagnostic only. This catches modifications of definitions underneath
unchanged claims, assumptions, and toolchain changes.

13 focused unittest methods passed (8 original, 5 new). The first source audit
correctly exposed a parenthesization mismatch in the manually transcribed
bivariate reference; it was corrected against the pinned source, not relaxed.
The receipt `docs/artcog_source_audit_receipt.json` records all fifteen matches.
No Lean binary/toolchain was available in the local environment, so this is not
an authenticated elaborated AST export; no proof verdict, kernel check, or
formal equivalence beyond pinned source text is asserted. Independently reviewed
reference semantics and actual Lean kernel execution remain necessary.

Reproduce from repository root: `python -m scripts.artcog_source_audit`,
`python -m unittest discover -s tests -p 'test_artcog*.py'`.
