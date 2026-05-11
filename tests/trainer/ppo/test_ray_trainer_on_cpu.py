import os

import torch
from omegaconf import OmegaConf

from verl.trainer.ppo.ray_trainer import RayPPOTrainer, Role


def _build_trainer(save_freq=230, total_training_steps=1150, global_steps=1146):
    trainer = object.__new__(RayPPOTrainer)
    trainer.config = OmegaConf.create({"trainer": {"save_freq": save_freq}})
    trainer.total_training_steps = total_training_steps
    trainer.global_steps = global_steps
    return trainer


def test_save_final_checkpoint_on_early_stop(monkeypatch):
    trainer = _build_trainer(global_steps=1146)
    saved_steps = []

    monkeypatch.setattr(trainer, "_save_checkpoint", lambda global_step=None: saved_steps.append(global_step))

    trainer._maybe_save_final_checkpoint_on_early_stop()

    assert saved_steps == [1145]


def test_skip_extra_save_when_last_step_already_hit_save_freq(monkeypatch):
    trainer = _build_trainer(global_steps=921)
    saved_steps = []

    monkeypatch.setattr(trainer, "_save_checkpoint", lambda global_step=None: saved_steps.append(global_step))

    trainer._maybe_save_final_checkpoint_on_early_stop()

    assert saved_steps == []


class _FakeWorkerGroup:
    def __init__(self):
        self.saved = []

    def save_checkpoint(self, local_path, remote_path, global_step, max_ckpt_to_keep=None):
        os.makedirs(local_path, exist_ok=True)
        with open(os.path.join(local_path, "saved_step.txt"), "w") as f:
            f.write(str(global_step))
        self.saved.append(
            {
                "local_path": local_path,
                "remote_path": remote_path,
                "global_step": global_step,
                "max_ckpt_to_keep": max_ckpt_to_keep,
            }
        )


class _FakeTrainDataLoader:
    def state_dict(self):
        return {"cursor": 1145}


def test_save_final_checkpoint_on_early_stop_persists_actual_step(tmp_path):
    trainer = object.__new__(RayPPOTrainer)
    trainer.config = OmegaConf.create(
        {
            "trainer": {
                "save_freq": 230,
                "default_local_dir": str(tmp_path),
                "default_hdfs_dir": None,
            },
            "actor_rollout_ref": {
                "actor": {
                    "checkpoint": {
                        "async_save": False,
                    }
                }
            },
        }
    )
    trainer.total_training_steps = 1150
    trainer.global_steps = 1146
    trainer.use_critic = True
    trainer.actor_rollout_wg = _FakeWorkerGroup()
    trainer.critic_wg = _FakeWorkerGroup()
    trainer.train_dataloader = _FakeTrainDataLoader()

    if torch.cuda.device_count() >= 2:
        allocations = [torch.empty(1, device=f"cuda:{idx}") for idx in range(2)]
        for tensor in allocations:
            tensor.fill_(1)
        torch.cuda.synchronize()

    trainer._maybe_save_final_checkpoint_on_early_stop()

    global_step_dir = tmp_path / "global_step_1145"
    assert global_step_dir.is_dir()
    assert (global_step_dir / "actor" / "saved_step.txt").read_text() == "1145"
    assert (global_step_dir / str(Role.Critic) / "saved_step.txt").read_text() == "1145"
    assert (tmp_path / "latest_checkpointed_iteration.txt").read_text() == "1145"

    dataloader_state = torch.load(global_step_dir / "data.pt", weights_only=False)
    assert dataloader_state == {"cursor": 1145}
