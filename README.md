# TD-Grokking

This repository contains the anonymized veRL-based training artifact for
TD-Grokking. It includes the dynamic root/subproblem sampler and the
paper-aligned `DeepScaleR-hard` training data.

The release intentionally does not include our experiment-specific reward
function. Training should use veRL's standard reward interface or a verifier
provided by the user.

## Contents

- `verl/`: veRL training code with the minimal hooks needed for dynamic
  curriculum sampling.
- `custom/research/td_grokking/dynamic_mix_sampler.py`: dynamic sampler for
  root/subproblem GRPO training.
- `data/DeepScaleR-hard/`: paper-aligned training data views.
- `configs/dynamic_mix_grpo.yaml`: config fragment for the dynamic sampler.
- `scripts/train_dynamic_mix_grpo.sh`: launch wrapper for a veRL GRPO run.
- `docs/DATA_SCHEMA.md`: row schema and sampler routing fields.
- `tests/td_grokking/test_dynamic_mix_sampler_on_cpu.py`: CPU smoke tests for
  the sampler logic.

## DeepScaleR-hard

The mathematical training corpus follows the names and counts used in the
paper.

| View | Rows | Definition |
| --- | ---: | --- |
| Root-only | 3,788 | Original zero-reward root prompts. |
| Sub-only | 14,717 | Self-contained subproblems derived from the same roots. |
| Mixed | 18,505 | Union of the two views, aligned by `root_problem_id`. |

Files:

- `data/DeepScaleR-hard/root_only.parquet`
- `data/DeepScaleR-hard/sub_only.parquet`
- `data/DeepScaleR-hard/mixed.parquet`
- `data/DeepScaleR-hard/manifest.json`

All released rows use `data_source = "DeepScaleR-hard"`. Row IDs are renamed as
`DeepScaleR-hard_000001` for roots and
`DeepScaleR-hard_000001_subproblem_1` for subproblems.

## Dynamic Sampling

The dynamic variant keeps the reward function unchanged and only changes which
training rows are active:

- every root row starts active;
- a root row with `0/8` successful rollouts activates its first-level
  subproblems;
- any root or subproblem row with at least `7/8` successful rollouts is retired.

The sampler writes optional state traces under `DYNAMIC_STATE_DIR`.

## Usage Sketch

Install the repository as a veRL checkout, then point the launch script to a
base model and, if needed, pass your standard veRL reward/verifier overrides:

```bash
python -m pip install -e .

export PROJECT_ROOT="$(pwd)"
export MODEL_PATH=/path/to/base_model
export TRAIN_DATA_PATH="${PROJECT_ROOT}/data/DeepScaleR-hard/mixed.parquet"
export VAL_DATA_PATH="${PROJECT_ROOT}/data/DeepScaleR-hard/root_only.parquet"

bash scripts/train_dynamic_mix_grpo.sh "$@"
```

Evaluation should use root prompts only. No decomposition guide, subproblem
list, partial solution, or intermediate answer should be included at evaluation
time.
