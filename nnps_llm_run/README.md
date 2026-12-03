# Language-model arm of study 31, psalmprax/non-neural-program-search (amendment 1)

A run branch: pushing `nnps-llm-run-*` starts `.github/workflows/nnps-llm-run.yml`, which fetches Microsoft's PROSE
benchmarks at the registered commit, checks their hashes, and asks `nvidia/nemotron-3-ultra-550b-a55b` (through this
repository's `NVIDIA_API_KEY`) to transform each task's held-out inputs. Answers are scored on the runner; the logs
carry only per-task scores, no task text and no answer. Never merged into `stage` or `master`.
