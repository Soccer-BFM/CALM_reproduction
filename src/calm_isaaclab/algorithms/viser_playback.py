"""Interactive controls for the Isaac Lab Viser visualizer."""

import math
import re
import time
from collections import deque
from pathlib import Path
from pickle import UnpicklingError

import numpy as np
import torch
import yaml
from isaaclab_visualizers.viser.viser_visualizer import ViserVisualizer

from .playback_registry import TASKS, profile_paths


STYLES = ("Run", "Walk 01", "Walk 02")
DIRECT = "Direct LLC (no HLC)"
LLC_NAME = re.compile(r"llc_(?:guard_4090_|4090_|local_corrected_)?\d{8}\.pth")


class PlaybackVisualizer(ViserVisualizer):
    """Let the playback loop handle pause and reset at control-step boundaries."""

    @property
    def server(self):
        return self._viewer._server

    @property
    def playback_paused(self):
        return super().is_training_paused()

    def is_training_paused(self):
        return False

    def consume_reset_request(self):
        return False

    def take_episode_reset(self):
        return super().consume_reset_request()


class PlaybackControls:
    def __init__(self, visualizer, project, args, error):
        self.visualizer = visualizer
        self.server = visualizer.server
        if self.server.get_port() != args.port:
            raise OSError(f"Viser could not bind local port {args.port}. Pick a free port with --port.")
        self.args = args
        self.project = project
        self.error = error
        self.presets = {
            task: {path.stem: path for path in profile_paths(project, task)}
            for task in TASKS
        }
        if args.profile:
            path = args.profile.resolve()
            self.presets[args.task][path.stem] = path
        self.tasks = tuple(task for task, spec in TASKS.items() if spec.player == "hrl_fsm" or self.presets[task])
        self.request: tuple[str, Path | None] | None = None
        self.command = None
        self.skill_command = None
        self.skill_folder = None
        self.task_folder = None
        self.weight_requests = deque(maxlen=1)
        self.apply_weights = None
        self.latent_display = None
        self.skill_reference_speeds = {}
        self.marker = None
        self.last_command = None
        self.camera_root = None
        self.camera_clients = set()
        self.display_ticks = 0

    def bind(self, policy, llc, hlc):
        gui = self.server.gui
        player = TASKS[self.args.task].player
        gui.set_panel_label("CALM · OvPhysX")
        with gui.add_folder("Playback"):
            active = f"**{self.args.task}**"
            if player == "hrl_fsm":
                active += f"  \nLLC `{llc.name}`  \nHLC `{hlc.name}` · every {policy.llc_steps} LLC steps"
            if self.error:
                active += f"\n\n{self.error}"
            status = gui.add_markdown(active)
            task = gui.add_dropdown("Task", self.tasks, initial_value=self.args.task)
            profiles = self.presets[self.args.task]
            choice = gui.add_dropdown("Checkpoint preset", tuple(profiles) or ("Published pair",),
                                      initial_value=self.args.profile.stem if self.args.profile else "Published pair")
            load = gui.add_button("Load task")

            @task.on_update
            async def _(_event):
                paths = self.presets[task.value]
                choice.options = tuple(paths) or ("Published pair",)

            @load.on_click
            async def _(_event):
                selected = task.value
                paths = self.presets[selected]
                if paths and choice.value not in paths:
                    return
                profile = paths.get(choice.value)
                current = self.args.profile.resolve() if self.args.profile else None
                if selected == self.args.task and profile == current:
                    return
                status.content = f"Loading **{selected}**…"
                self.request = selected, profile

        if player != "hrl_fsm":
            self._weight_controls(gui, policy, llc, hlc)
            with gui.add_folder("Latent", expand_by_default=False):
                self.latent_display = LatentDisplay(gui, policy, llc.name)

        with gui.add_folder("Controls"):
            self.speed_status = gui.add_markdown("**Actual speed** —")
            self.follow = gui.add_checkbox("Follow character", True)
            if player != "hrl_fsm":
                with gui.add_folder("Direct skill", visible=player == "calm") as self.skill_folder:
                    self._skill_controls(gui, policy)
            if player == "hrl":
                with gui.add_folder("HLC command") as self.task_folder:
                    self._task_controls(gui, policy)

        self.server.scene.set_up_direction("+z")
        self.server.initial_camera.position = (3.5, -4.0, 2.5)
        self.server.initial_camera.look_at = (0.0, 0.0, 0.9)
        print(f"Interactive CALM ready · {self.args.task} · LLC {llc.name} · HLC {hlc.name if hlc else 'off'}", flush=True)

    def _weight_controls(self, gui, policy, llc, hlc):
        profile = self.args.profile
        playback = self.project / "playback"
        current = yaml.safe_load(profile.read_text(encoding="utf-8"))
        llc_config = (profile.parent / current["llc_config"]).resolve()
        llc = llc.resolve()
        hlc = hlc.resolve() if hlc else None
        published = (self.project / "calm/data/models/calm_llc_reallusion_sword_shield.pth").resolve()
        known_llcs = {llc.name: llc}
        if published.is_file():
            known_llcs[published.name] = published
        for path in sorted((playback / "checkpoints").glob("llc_*.pth"), reverse=True):
            if LLC_NAME.fullmatch(path.name) and path.is_file():
                known_llcs.setdefault(path.name, path.resolve())

        known_hlcs = {}
        if hlc is not None:
            candidates = dict.fromkeys((profile, *self.presets[self.args.task].values()))
            if policy.hlc_task == "heading-conditioned":
                candidates.update(dict.fromkeys(sorted(playback.glob("4090-*-hlc*.yaml"))))
            for path in candidates:
                data = yaml.safe_load(path.read_text(encoding="utf-8"))
                if data.get("task", "heading-conditioned") != policy.hlc_task or "hlc_checkpoint" not in data:
                    continue
                checkpoint = (path.parent / data["hlc_checkpoint"]).resolve()
                config = (path.parent / data["hlc_config"]).resolve()
                paired_llc = (path.parent / data["llc_checkpoint"]).resolve()
                if checkpoint.is_file() and config.is_file():
                    known_hlcs.setdefault(checkpoint.name, (checkpoint, config, paired_llc))

        with gui.add_folder("Policy weights"):
            high = gui.add_dropdown("HLC weights", (*known_hlcs, DIRECT), initial_value=hlc.name if hlc else DIRECT)
            low = gui.add_dropdown("LLC weights", tuple(known_llcs), initial_value=llc.name)
            apply = gui.add_button("Apply weights")
            status = gui.add_markdown("")

        def show_active(error=""):
            running = f"**Active LLC** `{llc.name}`"
            if hlc is None:
                running += "  \n**Control** Direct LLC"
            else:
                paired_llc = known_hlcs[hlc.name][2]
                running += f"  \n**Active HLC** `{hlc.name}` · every {policy.llc_steps} LLC steps"
                running += f"  \n**HLC trained with** `{paired_llc.name}`"
                if paired_llc != llc:
                    running += "  \n**Cross-pair preview** · latent compatibility requires evaluation"
            status.content = running + (f"\n\n**Could not switch weights** · {error}" if error else "")

        @apply.on_click
        async def _(_event):
            self.weight_requests.append((high.value, low.value))

        loaded_hlc = hlc

        def apply_selected(high_name, low_name):
            nonlocal llc, hlc, loaded_hlc
            try:
                new_llc = known_llcs[low_name]
                new_hlc = None if high_name == DIRECT else known_hlcs[high_name][0]
                if (new_llc, new_hlc) == (llc, hlc):
                    show_active()
                    return
                policy.swap_weights(
                    llc=(new_llc, llc_config) if new_llc != llc else None,
                    hlc=known_hlcs[high_name][:2] if new_hlc is not None and new_hlc != loaded_hlc else None,
                    direct_control=new_hlc is None,
                )
            except (OSError, RuntimeError, ValueError, KeyError, TypeError, EOFError, UnpicklingError, yaml.YAMLError) as exc:
                show_active(str(exc))
                return
            llc, hlc = new_llc, new_hlc
            if hlc is not None:
                loaded_hlc = hlc
            self.skill_folder.visible = hlc is None
            if self.task_folder is not None:
                self.task_folder.visible = hlc is not None
                if self.marker is not None:
                    self.marker.visible = hlc is not None
            self.latent_display.clear()
            show_active()
            print(f"Switched policy · LLC {llc.name} · HLC {hlc.name if hlc else 'off'}", flush=True)

        self.apply_weights = apply_selected
        self.policy = policy
        show_active()

    def _skill_controls(self, gui, policy):
        names = tuple(meta.path.stem.removeprefix("RL_Avatar_").removesuffix("_Motion")
                      for meta in policy.library.metadata)
        # IDs preserve the manifest order, including entries with identical file names.
        options = tuple(f"{index} · {name}" for index, name in enumerate(names))
        skill = gui.add_dropdown("Skill", options, initial_value=options[policy.motion_id])
        duration = gui.add_slider("Transition steps", 0, 60, 1, 12)
        self.last_command = policy.motion_id

        def skill_command():
            motion_id = options.index(skill.value)
            if motion_id != self.last_command:
                policy.select_skill(motion_id, int(duration.value))
                self.last_command = motion_id

        self.skill_command = skill_command

    def _task_controls(self, gui, policy):
        if policy.hlc_task in ("heading", "heading-conditioned"):
            heading_angle = math.degrees(math.atan2(policy.heading[1], policy.heading[0])) % 360.0
            heading = gui.add_slider("Move direction (°)", 0.0, 360.0, 1.0, heading_angle)
            if policy.hlc_task == "heading-conditioned":
                style = gui.add_dropdown("Style", STYLES, initial_value=STYLES[policy.style])

                def apply_heading():
                    policy.set_heading_command(heading.value, style=STYLES.index(style.value))
            else:
                facing_angle = math.degrees(math.atan2(policy.facing[1], policy.facing[0])) % 360.0
                facing = gui.add_slider("Body facing (°)", 0.0, 360.0, 1.0, facing_angle)
                speed = gui.add_number("Target speed (m/s)", policy.speed, min=0.0, step=0.05)

                def apply_heading():
                    policy.set_heading_command(heading.value, facing_deg=facing.value, speed=speed.value)
            self.command = apply_heading
        elif policy.hlc_task in ("location", "reach"):
            axes = [gui.add_number(f"Target {axis} (m)", value, step=0.05)
                    for axis, value in zip("XYZ", policy.target_position)]
            self.marker = self.server.scene.add_icosphere("/calm/target", radius=0.065, color=(250, 176, 53))

            def apply_position():
                position = tuple(widget.value for widget in axes)
                policy.set_target_position(position)
                self.marker.position = position if len(position) == 3 else (*position, 0.065)

            self.command = apply_position

    def wait_for_step(self, env):
        """Return a reset flag or stop this scene when the user picks another task."""
        while self.request is None and self.visualizer.is_running():
            clients = self.server.get_clients()
            if clients:
                if self.weight_requests:
                    self.apply_weights(*self.weight_requests.popleft())
                command = self.skill_command if self.skill_command and self.policy.direct_control else self.command
                if command:
                    try:
                        command()
                    except ValueError:
                        # An invalid numeric field can be edited again while the last valid command remains active.
                        pass
                self._follow_character(env, clients)
                if self.display_ticks == 1 or self.display_ticks % 6 == 0:
                    self._show_speed(env)
                if self.visualizer.take_episode_reset():
                    return True
                if not self.visualizer.playback_paused:
                    return False
                self.visualizer.step(0.0)
            else:
                self.camera_clients.clear()
            time.sleep(env.step_dt)
        return None

    def _show_speed(self, env):
        speed = float(env.humanoid.data.root_link_lin_vel_w.torch[0, :2].norm())
        status = f"**Actual speed** {speed:.2f} m/s"
        if self.skill_command and self.policy.direct_control:
            motion_id = self.policy.motion_id
            if motion_id not in self.skill_reference_speeds:
                self.skill_reference_speeds[motion_id] = self.policy.library.mean_planar_speed(motion_id)
            reference = self.skill_reference_speeds[motion_id]
            status += f"  \n**Command speed (motion reference)** {reference:.2f} m/s"
        self.speed_status.content = status

    def _follow_character(self, env, clients):
        self.display_ticks += 1
        if self.display_ticks % 3:
            return
        # Track translation in the ground plane while retaining the user's orbit and zoom.
        x, y = env.humanoid.data.root_link_pose_w.torch[0, :2].tolist()
        position = np.array((x, y, 0.0))
        old = self.camera_root if self.camera_root is not None else position
        if self.follow.value:
            with self.server.atomic():
                for client_id, client in clients.items():
                    delta = position - (old if client_id in self.camera_clients else 0.0)
                    if np.any(delta):
                        look_at = client.camera.look_at + delta
                        client.camera.position = client.camera.position + delta
                        client.camera.look_at = look_at
        self.camera_root = position
        self.camera_clients = set(clients)


class LatentDisplay:
    def __init__(self, gui, policy, reference_name):
        import plotly.graph_objects as go

        self.policy = policy
        policy.capture_latent = True
        ids = torch.arange(policy.library.num_motions(), device=policy.device).repeat_interleave(4)
        phases = torch.linspace(0, 0.75, 4, device=policy.device).repeat(policy.library.num_motions())
        times = policy.library.get_motion_length(ids) * phases
        calibration = policy.encode_motion(ids, times).cpu().numpy()
        self.center = calibration.mean(axis=0)
        _, _, vectors = np.linalg.svd(calibration - self.center, full_matrices=False)
        self.basis = vectors[:3].T
        reference = (calibration - self.center) @ self.basis
        if np.max(np.abs(reference)) < 1e-5:
            self.basis = np.eye(policy.latent_size, 3)
            reference = (calibration - self.center) @ self.basis
        span = 1.0 + np.abs(self.center @ self.basis)
        gui.add_markdown(f"**PCA calibration** · motion samples from `{reference_name}` at scene load")
        self.metrics = gui.add_markdown("")
        self.figure = go.Figure([
            go.Scatter3d(x=reference[:, 0], y=reference[:, 1], z=reference[:, 2], mode="markers",
                         marker=dict(size=2, opacity=0.35, color="#8494a3"), name="Motion samples"),
            go.Scatter3d(mode="lines+markers", marker=dict(size=3, color="#008d83"), name="Recent latent"),
            go.Scatter3d(mode="markers", marker=dict(size=6, color="#d26931"), name="Current latent"),
        ])
        axes = {f"{axis}axis": dict(title=f"PC{index}", range=[-limit, limit])
                for index, (axis, limit) in enumerate(zip("xyz", span, strict=True), 1)}
        self.figure.update_layout(scene=dict(**axes, aspectmode="cube"), uirevision="latent",
                                  margin=dict(l=0, r=0, t=6, b=0), showlegend=False)
        self.plot = gui.add_plotly(self.figure, aspect=1.1)
        self.history = deque(maxlen=40)
        self.clear()

    def clear(self):
        self.history.clear()
        self.previous = None
        self.angle = None
        self.ticks = 0
        self.metrics.content = "Waiting for the next control step…"
        for trace in self.figure.data[1:]:
            trace.x, trace.y, trace.z = (), (), ()
        self.plot.figure = self.figure

    def update(self):
        z = self.policy.latent[0].cpu().numpy().copy()
        if self.previous is None or not np.array_equal(z, self.previous):
            if self.previous is not None:
                scale = np.linalg.norm(z) * np.linalg.norm(self.previous)
                self.angle = math.degrees(math.acos(float(np.clip(z @ self.previous / scale, -1, 1)))) if scale else None
            self.previous = z
            self.history.append((z - self.center) @ self.basis)
        self.ticks += 1
        if (self.ticks - 1) % 6:
            return
        raw = self.policy.latent_before_normalization
        before = f"{float(raw.reshape(-1)[0]):.3f}" if raw is not None else "—"
        angle = f"{self.angle:.1f}°" if self.angle is not None else "—"
        source = "Before HLC normalization (clipped)" if not self.policy.direct_control else "Before blend normalization"
        self.metrics.content = (f"**{len(z)}D z sent to LLC** · norm {np.linalg.norm(z):.3f}  \n"
                                f"{source} {before} · last change {angle}")
        points = np.asarray(self.history)
        for trace, values in zip(self.figure.data[1:], (points, points[-1:]), strict=True):
            trace.x, trace.y, trace.z = values.T.tolist()
        self.plot.figure = self.figure
