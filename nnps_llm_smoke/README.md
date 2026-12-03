# Language-model smoke test for psalmprax/non-neural-program-search (study 31)

A run branch: pushing `nnps-llm-smoke-*` starts `.github/workflows/nnps-llm-smoke.yml`, which uses this repository's
`NVIDIA_API_KEY` secret to list the models NVIDIA's hosted API offers and to try each candidate on 30 development
tasks (`tasks.json`: 15 synthetic date/number tasks written for that project, 15 BUSTLE tasks from
google-research/crossbeam, Apache-2.0). No task of study 31's test set is here. Never merged into `stage` or `master`.
