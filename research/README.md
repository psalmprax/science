# Research registry

This folder contains machine-readable, provenance-aware research inputs for APEDP-X.

- [Scientific methods and discovery registry](scientific_methods_registry.json): 33 curated sources, ten capabilities, eight benchmark families, repository mapping and supplementary review references.
- [Knowledge-base guide](../docs/SCIENTIFIC_METHODS_KNOWLEDGE_BASE.md): verdicts, evidence classes, mapping rules, existing artifacts and limitations.

Validate from the repository root:

```bash
python -m apedp_dyn.research.registry
pytest -q tests/test_scientific_methods_registry.py
```

The registry does not infer scientific novelty or reproduce cited methods. A source must never be treated as implemented merely because it appears in a challenge fixture or literature review.
