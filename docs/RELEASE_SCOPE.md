# Release Scope

This artifact is scoped to the TD-Grokking dynamic sampling mechanism and the
paper-aligned `DeepScaleR-hard` training data.

Included:

- a veRL checkout with minimal dynamic sampler hooks;
- dynamic root/subproblem sampler code;
- launch/config files for dynamic mixed GRPO;
- `DeepScaleR-hard` root-only, sub-only, and mixed training views;
- CPU tests for the sampler transitions.

Excluded:

- experiment-specific reward-function implementations;
- checkpoints, logs, rollout dumps, host paths, account names, and private
  infrastructure scripts;
- evaluation outputs and non-anonymized experiment artifacts.
