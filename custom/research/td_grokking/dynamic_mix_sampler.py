"""Dynamic root/subproblem curriculum sampler for a TD-Grokking root/subproblem mix corpus."""

from __future__ import annotations

import json
import math
import os
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from verl import DataProto
from verl.experimental.dataset.sampler import AbstractCurriculumSampler


class DynamicMixItem:
    __slots__ = ("index", "problem_id", "root_problem_id", "train_variant")

    def __init__(self, index: int, problem_id: str, root_problem_id: str, train_variant: str):
        self.index = index
        self.problem_id = problem_id
        self.root_problem_id = root_problem_id
        self.train_variant = train_variant


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_int(value: Any) -> int | None:
    if isinstance(value, np.generic):
        value = value.item()
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_str(value: Any, default: str = "") -> str:
    if isinstance(value, np.generic):
        value = value.item()
    if value is None:
        return default
    text = str(value)
    return text if text else default


def _get_config_value(config: Any, key: str, default: Any) -> Any:
    if config is None:
        return default
    getter = getattr(config, "get", None)
    if getter is None:
        return default
    return getter(key, default)


def _get_sampler_config(data_config: Any) -> Any:
    return _get_config_value(data_config, "sampler", None)


def _config_int(config: Any, key: str, default: int) -> int:
    value = _get_config_value(config, key, os.getenv(key.upper(), default))
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _config_float(config: Any, key: str, default: float) -> float:
    value = _get_config_value(config, key, os.getenv(key.upper(), default))
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _config_str(config: Any, key: str, default: str | None) -> str | None:
    value = _get_config_value(config, key, os.getenv(key.upper(), default if default is not None else ""))
    if value is None:
        return default
    text = str(value)
    return text if text else default


def infer_train_variant(problem_id: str, extra_info: dict[str, Any]) -> str:
    variant = _as_str(extra_info.get("train_variant")).lower()
    if variant in {"origin_only", "root", "origin"}:
        return "origin_only"
    if variant in {"sub_only", "subproblem", "sub"}:
        return "sub_only"
    if "_subproblem_" in problem_id.lower() or _as_str(extra_info.get("subproblem_id")):
        return "sub_only"
    return "origin_only"


def infer_root_problem_id(problem_id: str, extra_info: dict[str, Any]) -> str:
    root_id = _as_str(extra_info.get("root_problem_id"))
    if root_id:
        return root_id
    match = re.match(r"^(.*)_subproblem_\d+$", problem_id)
    if match:
        return match.group(1)
    return problem_id


class DynamicMixCurriculumSampler(AbstractCurriculumSampler):
    """Sample roots first, activate subproblems for dead roots, and retire easy rows."""

    def __init__(self, data_source, data_config):
        self.data_source = data_source
        sampler_config = _get_sampler_config(data_config)

        seed = _get_config_value(data_config, "seed", None)
        self.rng = random.Random(int(seed) if seed is not None else None)
        self.epoch_size = _config_int(sampler_config, "epoch_size", len(data_source))
        self.rollout_n = _config_int(sampler_config, "rollout_n", 8)
        self.root_low_correct_count = _config_int(sampler_config, "root_low_correct_count", 0)
        self.easy_retire_correct_count = _config_int(
            sampler_config,
            "easy_retire_correct_count",
            max(1, math.floor(0.8 * self.rollout_n) + 1),
        )
        self.window_steps = max(1, _config_int(sampler_config, "window_steps", 1))
        self.correct_reward_min = _config_float(sampler_config, "correct_reward_min", 0.0)
        self.max_trace_items = max(1, _config_int(sampler_config, "max_trace_items", 128))
        self.state_dir = _config_str(sampler_config, "state_dir", None)
        if self.state_dir is not None:
            Path(self.state_dir).mkdir(parents=True, exist_ok=True)

        self.items: dict[int, DynamicMixItem] = {}
        self.root_indices: set[int] = set()
        self.sub_indices: set[int] = set()
        self.sub_indices_by_root: dict[str, list[int]] = defaultdict(list)
        self._load_dataset_index()

        if not self.root_indices:
            raise ValueError("DynamicMixCurriculumSampler found no origin/root rows in the dataset")

        self.active_indices: set[int] = set(self.root_indices)
        self.retired_indices: set[int] = set()
        self.activated_roots: set[str] = set()
        self.recovered_roots_after_activation: set[str] = set()
        self.root_first_activation_step: dict[str, int] = {}
        self.root_first_nonzero_step: dict[str, int] = {}
        self._low_window_counts: dict[int, int] = defaultdict(int)
        self._easy_window_counts: dict[int, int] = defaultdict(int)
        self._active_version = 0
        self._update_count = 0

        print(
            "DynamicMixCurriculumSampler initialized: "
            f"roots={len(self.root_indices)} subs={len(self.sub_indices)} "
            f"epoch_size={self.epoch_size} low<={self.root_low_correct_count}/{self.rollout_n} "
            f"easy>={self.easy_retire_correct_count}/{self.rollout_n} window={self.window_steps}"
        )

    def _load_dataset_index(self) -> None:
        for index in range(len(self.data_source)):
            row = self._get_row(index)
            extra_info = _as_dict(row.get("extra_info"))
            problem_id = _as_str(row.get("problem_id") or extra_info.get("problem_id"), f"row_{index}")
            train_variant = infer_train_variant(problem_id, extra_info)
            root_problem_id = infer_root_problem_id(problem_id, extra_info)
            item = DynamicMixItem(
                index=index,
                problem_id=problem_id,
                root_problem_id=root_problem_id,
                train_variant=train_variant,
            )
            self.items[index] = item
            if train_variant == "sub_only":
                self.sub_indices.add(index)
                self.sub_indices_by_root[root_problem_id].append(index)
            else:
                self.root_indices.add(index)

    def _get_row(self, index: int) -> dict[str, Any]:
        dataframe = getattr(self.data_source, "dataframe", None)
        if dataframe is not None:
            return dict(dataframe[index])
        return dict(self.data_source[index])

    def __iter__(self):
        yielded = 0
        active_version = -1
        cycle: list[int] = []

        while yielded < self.epoch_size:
            if active_version != self._active_version or not cycle:
                cycle = self._sample_cycle()
                active_version = self._active_version
            yield cycle.pop()
            yielded += 1

    def __len__(self) -> int:
        return self.epoch_size

    def _sample_cycle(self) -> list[int]:
        pool = sorted(self.active_indices - self.retired_indices)
        if not pool:
            pool = sorted(self.root_indices - self.retired_indices)
        if not pool:
            pool = sorted(self.root_indices)
        self.rng.shuffle(pool)
        return pool

    def update(self, batch: DataProto) -> dict[str, float]:
        self._update_count += 1
        step = _as_int(batch.meta_info.get("global_steps")) or self._update_count

        reward_scores = self._reward_scores(batch)
        row_ids = self._row_ids(batch)
        if reward_scores is None or row_ids is None:
            metrics = self._empty_metrics()
            self._write_state(step, metrics, [], [], [], [], [], [])
            return metrics

        grouped_scores: dict[int, list[float]] = defaultdict(list)
        for row_id, score in zip(row_ids, reward_scores, strict=False):
            index = _as_int(row_id)
            if index is not None and index in self.items:
                grouped_scores[index].append(float(score))

        observed = []
        root_accs = []
        root_zero_flags = []
        root_easy_flags = []
        sub_accs = []
        sub_easy_flags = []
        dead_root_ids = []
        activated_root_ids = []
        activated_sub_ids = []
        retired_item_ids = []

        for index, scores in grouped_scores.items():
            item = self.items[index]
            total = len(scores)
            correct = sum(score > self.correct_reward_min for score in scores)
            acc = correct / total if total else 0.0
            easy_threshold = self._easy_threshold(total)
            is_easy = total > 0 and correct >= easy_threshold
            is_dead_root = item.train_variant != "sub_only" and total > 0 and correct <= self.root_low_correct_count

            observed.append(
                {
                    "dataset_row_id": index,
                    "problem_id": item.problem_id,
                    "root_problem_id": item.root_problem_id,
                    "train_variant": item.train_variant,
                    "correct": correct,
                    "total": total,
                    "acc": acc,
                }
            )

            if item.train_variant == "sub_only":
                sub_accs.append(acc)
                sub_easy_flags.append(is_easy)
            else:
                root_accs.append(acc)
                root_zero_flags.append(is_dead_root)
                root_easy_flags.append(is_easy)
                if correct > 0:
                    self.root_first_nonzero_step.setdefault(item.root_problem_id, step)
                    if item.root_problem_id in self.activated_roots:
                        self.recovered_roots_after_activation.add(item.root_problem_id)
                if is_dead_root:
                    dead_root_ids.append(item.root_problem_id)
                    self._low_window_counts[index] += 1
                else:
                    self._low_window_counts[index] = 0

            if is_easy:
                self._easy_window_counts[index] += 1
            else:
                self._easy_window_counts[index] = 0

            if (
                item.train_variant != "sub_only"
                and self._low_window_counts[index] >= self.window_steps
                and item.root_problem_id not in self.activated_roots
            ):
                activated_root_ids.append(item.root_problem_id)
                self.activated_roots.add(item.root_problem_id)
                self.root_first_activation_step.setdefault(item.root_problem_id, step)
                for sub_index in self.sub_indices_by_root.get(item.root_problem_id, []):
                    if sub_index not in self.retired_indices and sub_index not in self.active_indices:
                        self.active_indices.add(sub_index)
                        activated_sub_ids.append(self.items[sub_index].problem_id)

            if self._easy_window_counts[index] >= self.window_steps and index not in self.retired_indices:
                self.retired_indices.add(index)
                self.active_indices.discard(index)
                retired_item_ids.append(item.problem_id)

        if activated_sub_ids or retired_item_ids:
            self._active_version += 1

        metrics = self._metrics(
            root_accs=root_accs,
            root_zero_flags=root_zero_flags,
            root_easy_flags=root_easy_flags,
            sub_accs=sub_accs,
            sub_easy_flags=sub_easy_flags,
            dead_root_ids=dead_root_ids,
            activated_root_ids=activated_root_ids,
            activated_sub_ids=activated_sub_ids,
            retired_item_ids=retired_item_ids,
        )
        self._write_state(
            step,
            metrics,
            observed,
            dead_root_ids,
            activated_root_ids,
            activated_sub_ids,
            retired_item_ids,
            grouped_scores.keys(),
        )
        return metrics

    def _reward_scores(self, batch: DataProto) -> np.ndarray | None:
        if batch.batch is None:
            return None
        if "token_level_scores" in batch.batch.keys():
            tensor = batch.batch["token_level_scores"]
        elif "rm_scores" in batch.batch.keys():
            tensor = batch.batch["rm_scores"]
        else:
            return None
        return tensor.sum(-1).detach().cpu().numpy()

    def _row_ids(self, batch: DataProto) -> np.ndarray | None:
        for key in ("dataset_row_id", "index"):
            if key in batch.non_tensor_batch:
                return batch.non_tensor_batch[key]
        return None

    def _easy_threshold(self, observed_rollouts: int) -> int:
        if observed_rollouts == self.rollout_n:
            return self.easy_retire_correct_count
        return max(1, math.floor(0.8 * observed_rollouts) + 1)

    def _empty_metrics(self) -> dict[str, float]:
        return self._metrics([], [], [], [], [], [], [], [], [])

    def _metrics(
        self,
        root_accs: list[float],
        root_zero_flags: list[bool],
        root_easy_flags: list[bool],
        sub_accs: list[float],
        sub_easy_flags: list[bool],
        dead_root_ids: list[str],
        activated_root_ids: list[str],
        activated_sub_ids: list[str],
        retired_item_ids: list[str],
    ) -> dict[str, float]:
        active_roots = sum(1 for index in self.active_indices if self.items[index].train_variant != "sub_only")
        active_subs = sum(1 for index in self.active_indices if self.items[index].train_variant == "sub_only")
        retired_roots = sum(1 for index in self.retired_indices if self.items[index].train_variant != "sub_only")
        retired_subs = sum(1 for index in self.retired_indices if self.items[index].train_variant == "sub_only")
        activated_count = len(self.activated_roots)
        recovered_count = len(self.recovered_roots_after_activation)

        return {
            "dynamic/root_acc_mean": self._mean(root_accs),
            "dynamic/root_acc_zero_frac": self._frac(root_zero_flags),
            "dynamic/root_acc_ge_7_8_frac": self._frac(root_easy_flags),
            "dynamic/sub_acc_mean": self._mean(sub_accs),
            "dynamic/sub_acc_ge_7_8_frac": self._frac(sub_easy_flags),
            "dynamic/active_roots": float(active_roots),
            "dynamic/active_subs": float(active_subs),
            "dynamic/retired_roots": float(retired_roots),
            "dynamic/retired_subs": float(retired_subs),
            "dynamic/activated_subs_this_step": float(len(activated_sub_ids)),
            "dynamic/retired_items_this_step": float(len(retired_item_ids)),
            "dynamic/dead_roots_seen": float(len(set(dead_root_ids))),
            "dynamic/root_to_sub_activation_rate": (
                float(len(activated_root_ids)) / float(len(set(dead_root_ids))) if dead_root_ids else 0.0
            ),
            "dynamic/root_recovery_rate": float(recovered_count) / float(activated_count) if activated_count else 0.0,
            "dynamic/root_first_nonzero_seen": float(len(self.root_first_nonzero_step)),
            "dynamic/root_first_nonzero_step_mean": self._mean(list(self.root_first_nonzero_step.values())),
        }

    @staticmethod
    def _mean(values: list[float] | list[int]) -> float:
        return float(sum(values) / len(values)) if values else 0.0

    @staticmethod
    def _frac(flags: list[bool]) -> float:
        return float(sum(bool(flag) for flag in flags) / len(flags)) if flags else 0.0

    def _write_state(
        self,
        step: int,
        metrics: dict[str, float],
        observed: list[dict[str, Any]],
        dead_root_ids: list[str],
        activated_root_ids: list[str],
        activated_sub_ids: list[str],
        retired_item_ids: list[str],
        grouped_indices,
    ) -> None:
        if self.state_dir is None:
            return

        grouped_indices = list(grouped_indices)
        sampled_ids = [self.items[index].problem_id for index in grouped_indices[: self.max_trace_items]]
        payload = {
            "step": step,
            "active_roots": int(metrics["dynamic/active_roots"]),
            "active_subs": int(metrics["dynamic/active_subs"]),
            "retired_roots": int(metrics["dynamic/retired_roots"]),
            "retired_subs": int(metrics["dynamic/retired_subs"]),
            "dead_root_ids": sorted(set(dead_root_ids))[: self.max_trace_items],
            "activated_root_ids": activated_root_ids[: self.max_trace_items],
            "activated_subproblem_ids": activated_sub_ids[: self.max_trace_items],
            "retired_item_ids": retired_item_ids[: self.max_trace_items],
            "sampled_dataset_row_ids": grouped_indices[: self.max_trace_items],
            "sampled_problem_ids": sampled_ids,
            "observed": observed[: self.max_trace_items],
            "root_first_activation_step": dict(sorted(self.root_first_activation_step.items())[: self.max_trace_items]),
            "root_first_nonzero_step": dict(sorted(self.root_first_nonzero_step.items())[: self.max_trace_items]),
            "recovered_roots_after_activation": sorted(self.recovered_roots_after_activation)[: self.max_trace_items],
            "metrics": metrics,
        }
        path = Path(self.state_dir) / f"step_{step}.jsonl"
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
