# DeepScaleR-hard Data Schema

The dynamic sampler expects the `DeepScaleR-hard` mixed veRL training dataset.
Each row preserves identifiers in `extra_info`.

Root row:

```json
{
  "problem_id": "DeepScaleR-hard_000001",
  "extra_info": {
    "train_variant": "origin_only",
    "root_problem_id": "DeepScaleR-hard_000001"
  }
}
```

Subproblem row:

```json
{
  "problem_id": "DeepScaleR-hard_000001_subproblem_1",
  "extra_info": {
    "train_variant": "sub_only",
    "root_problem_id": "DeepScaleR-hard_000001",
    "subproblem_id": "subproblem_1"
  }
}
```

The sampler starts with root rows active. If a root receives `0/8` correct rollouts, its subproblems become active. If a root or subproblem reaches `7/8` correct rollouts, that row is retired.

The release provides three paper-aligned views:

- `data/DeepScaleR-hard/root_only.parquet`: 3,788 original zero-reward root prompts.
- `data/DeepScaleR-hard/sub_only.parquet`: 14,717 self-contained subproblems.
- `data/DeepScaleR-hard/mixed.parquet`: 18,505 rows, the union of the two views.

All three views use `data_source = "DeepScaleR-hard"` to match the paper.
