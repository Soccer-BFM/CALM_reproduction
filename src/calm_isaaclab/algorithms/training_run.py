"""Checkpoint cadence and timing shared by the CALM training levels."""

import statistics
import time
from collections import deque
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


class TrainingRun:
    def save(self, fn):
        path = Path(fn).with_suffix(".pth")
        with NamedTemporaryFile(dir=path.parent, suffix=".pth", delete=False) as temporary:
            temporary_path = Path(temporary.name)
        try:
            torch.save(self.get_full_state_weights(), temporary_path)
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)
        print(f"Saved checkpoint {path}", flush=True)

    def run(self, *, resume=None, keep_checkpoints=None):
        try:
            self._run(resume=resume, keep_checkpoints=keep_checkpoints)
        finally:
            self.writer.close()

    def _run(self, *, resume, keep_checkpoints):
        self.init_tensors()
        if resume is not None:
            self.set_full_state_weights(torch.load(resume, map_location="cpu", weights_only=True))
        self.obs = self.env_reset()
        self._init_train()
        torch.cuda.synchronize(self.ppo_device)
        durations = deque(maxlen=10)
        total_time = 0.0
        checkpoint = Path(self.nn_dir) / self.config["name"]
        print(
            f"training settings envs={self.num_actors} horizon={self.horizon_length} "
            f"ppo_minibatch={self.minibatch_size} "
            f"sim={self.vec_env.task.device} policy={self.ppo_device} resume_epoch={self.epoch_num}",
            flush=True,
        )
        print(f"training logs {self.summaries_dir}", flush=True)

        failure_count = 0
        amp_outlier_count = 0
        while self.epoch_num < self.max_epochs:
            epoch = self.update_epoch()
            start = time.perf_counter()
            info = self.train_epoch()
            torch.cuda.synchronize(self.ppo_device)
            elapsed = time.perf_counter() - start
            total_time += elapsed
            frame = self.frame
            self.frame += self.curr_frames
            self._log_train_info(info, frame)
            self.algo_observer.after_print_stats(frame, epoch, total_time)
            if self.game_rewards.current_size:
                metrics = (("rewards0", self._get_mean_rewards().item()), ("episode_lengths", self.game_lengths.get_mean().item()))
                for name, value in metrics:
                    for unit, step in (("iter", epoch), ("frame", frame), ("time", total_time)):
                        self.writer.add_scalar(f"{name}/{unit}", value, step)
            cumulative_failures = int(self.vec_env.task.invalid_transition_count)
            invalid_transitions = cumulative_failures - failure_count
            failure_count = cumulative_failures
            cumulative_amp_outliers = int(self.vec_env.task.amp_outlier_count)
            amp_outliers = cumulative_amp_outliers - amp_outlier_count
            amp_outlier_count = cumulative_amp_outliers
            peak_mib = torch.cuda.max_memory_reserved(self.ppo_device) / 2**20
            for tag, value in {
                "info/epochs": epoch,
                "performance/total_fps": self.curr_frames / elapsed,
                "performance/step_fps": self.curr_frames / info["play_time"],
                "diagnostics/nonfinite_physics_transitions": invalid_transitions,
                "diagnostics/out_of_range_amp_transitions": amp_outliers,
                "performance/iteration_s": elapsed,
                "performance/update_s": elapsed - info["play_time"],
                "performance/rollout_s": info["play_time"],
                "performance/torch_reserved_peak_mib": peak_mib,
            }.items():
                self.writer.add_scalar(tag, value, frame)

            if epoch > 1:
                durations.append(elapsed)
            eta = statistics.median(durations or [elapsed]) * (self.max_epochs - epoch)
            print(
                f"iter {epoch}/{self.max_epochs} rollout={info['play_time']:.3f}s "
                f"update={elapsed - info['play_time']:.3f}s total={elapsed:.3f}s "
                f"eta={eta:.0f}s torch_peak={peak_mib:.0f}MiB invalid={invalid_transitions} amp_outliers={amp_outliers}",
                flush=True,
            )
            periodic_save = self.save_freq > 0 and epoch % self.save_freq == 0
            if periodic_save or epoch == self.max_epochs:
                self.save(str(checkpoint))
                if self._save_intermediate or keep_checkpoints is not None:
                    self.save(f"{checkpoint}_{epoch:08d}")
                    if keep_checkpoints is not None:
                        snapshots = sorted(checkpoint.parent.glob(checkpoint.name + "_" + "[0-9]" * 8 + ".pth"))
                        for old in snapshots[:-keep_checkpoints]:
                            old.unlink()
                self.writer.flush()
