"""Bind the frozen CALM locomotion and motion latents to a task-solving FSM."""

import torch

from .models import Policy, read_params


class FsmPolicy:
    def __init__(self, task, llc_checkpoint, hlc_checkpoint, train_dir):
        llc_params = read_params(train_dir / "calm_humanoid.yaml")
        hlc_params = read_params(train_dir / "hrl_humanoid_fsm.yaml")
        self.llc = Policy(llc_checkpoint, llc_params, device=task.device)
        self.hlc = Policy(hlc_checkpoint, hlc_params, device=task.device, level="hlc")
        self.llc_steps = hlc_params["config"]["llc_steps"]
        self.proprioception = self.llc.obs_norm.running_mean.numel()
        if (
            task.get_task_obs_size() != 3
            or task.cfg.observation_space != self.proprioception + 3
            or self.hlc.obs_norm.running_mean.numel() != task.cfg.observation_space
            or self.hlc.latent_size != self.llc.latent_size
        ):
            raise ValueError("CALM FSMs require compatible LLC and precision-trained HLC checkpoints with task observations.")

        self.motion_latents = self._encode_motion_library(task)
        self.remaining = torch.zeros(task.num_envs, device=task.device, dtype=torch.long)
        self.motion_id = torch.full_like(self.remaining, -1)
        self.latent = torch.zeros(task.num_envs, self.llc.latent_size, device=task.device)

    @torch.inference_mode()
    def _encode_motion_library(self, task):
        ids = torch.arange(task.motion_lib.num_motions(), device=task.device)
        lengths = task.motion_lib.get_motion_length(ids)
        steps = task.cfg.encoder_steps
        window = steps * task.step_dt
        times = torch.minimum((lengths - window).clamp_min(0.0) / 2.0 + window, lengths)
        return self.llc.encode(task.motion_obs.history(ids, times, steps, clamp_start=False).flatten(1))

    @torch.inference_mode()
    def action(self, observation, override_motion, done):
        if done is not None:
            self.remaining[done] = 0
        update = self.remaining == 0
        locomotion = update & (override_motion < 0)
        override = update & ~locomotion
        if locomotion.any():
            self.latent[locomotion] = torch.nn.functional.normalize(self.hlc.action(observation[locomotion]), dim=-1)
        if override.any():
            selected = self.motion_latents[override_motion[override]].clamp(-1.0, 1.0)
            self.latent[override] = torch.nn.functional.normalize(selected, dim=-1)
        self.motion_id[update] = override_motion[update]
        self.remaining[update] = self.llc_steps
        self.remaining.sub_(1)
        return self.llc.action(observation[:, :self.proprioception], self.latent)
