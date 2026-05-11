import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from verl import DataProto


def _load_sampler_module():
    archive_root = Path(__file__).resolve().parents[2]
    path = archive_root / "custom/research/td_grokking/dynamic_mix_sampler.py"
    spec = importlib.util.spec_from_file_location("dynamic_mix_sampler_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["dynamic_mix_sampler_test"] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


dynamic_mix_sampler = _load_sampler_module()


class MockMixDataset:
    def __init__(self):
        self.rows = [
            {"problem_id": "root_a", "extra_info": {"train_variant": "origin_only", "root_problem_id": "root_a"}},
            {"problem_id": "root_b", "extra_info": {"train_variant": "origin_only", "root_problem_id": "root_b"}},
            {"problem_id": "root_a_subproblem_1", "extra_info": {"train_variant": "sub_only", "root_problem_id": "root_a"}},
        ]
        self.dataframe = self.rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def _sampler(tmp_path):
    config = OmegaConf.create(
        {
            "seed": 1,
            "sampler": {
                "rollout_n": 8,
                "root_low_correct_count": 0,
                "easy_retire_correct_count": 7,
                "window_steps": 1,
                "state_dir": str(tmp_path),
            },
        }
    )
    return dynamic_mix_sampler.DynamicMixCurriculumSampler(MockMixDataset(), config)


def _batch(row_id, correct):
    scores = [1.0] * correct + [0.0] * (8 - correct)
    return DataProto.from_dict(
        tensors={"token_level_scores": torch.tensor(scores, dtype=torch.float32).view(8, 1)},
        non_tensors={"dataset_row_id": np.array([row_id] * 8, dtype=object)},
        meta_info={"global_steps": 1},
    )


def test_zero_of_eight_activates_children(tmp_path):
    sampler = _sampler(tmp_path)
    assert sampler.active_indices == {0, 1}

    metrics = sampler.update(_batch(0, 0))

    assert 2 in sampler.active_indices
    assert metrics["dynamic/activated_subs_this_step"] == 1.0
    assert metrics["dynamic/dead_roots_seen"] == 1.0
    assert list(tmp_path.glob("step_1.jsonl"))


def test_seven_or_eight_of_eight_retires_row(tmp_path):
    sampler = _sampler(tmp_path)

    metrics = sampler.update(_batch(1, 7))

    assert 1 in sampler.retired_indices
    assert 1 not in sampler.active_indices
    assert metrics["dynamic/retired_items_this_step"] == 1.0
    assert metrics["dynamic/root_acc_ge_7_8_frac"] == 1.0


def test_six_of_eight_stays_active(tmp_path):
    sampler = _sampler(tmp_path)

    metrics = sampler.update(_batch(1, 6))

    assert 1 in sampler.active_indices
    assert 1 not in sampler.retired_indices
    assert metrics["dynamic/retired_items_this_step"] == 0.0
    assert metrics["dynamic/root_acc_ge_7_8_frac"] == 0.0
