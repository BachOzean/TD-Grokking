# DeepScaleR-hard

This directory contains the paper-aligned TD-Grokking mathematical training
corpus.

| File | Rows | Use |
| --- | ---: | --- |
| `root_only.parquet` | 3,788 | Original zero-reward root prompts. |
| `sub_only.parquet` | 14,717 | Self-contained decomposed subproblems. |
| `mixed.parquet` | 18,505 | Root and subproblem union for mixed or dynamic training. |
| `manifest.json` | n/a | Counts, SHA256 hashes, and ID format. |

Each row follows the veRL parquet schema and includes `prompt`, `reward_model`,
`extra_info`, and `problem_id`. The `extra_info` dictionary contains:

- `train_variant`: `origin_only` or `sub_only`;
- `root_problem_id`: stable alignment key shared by a root and its subproblems;
- `subproblem_id`: present for subproblem rows when available.

The dynamic sampler uses `train_variant` and `root_problem_id`; it does not
depend on any project-specific reward-function code.
