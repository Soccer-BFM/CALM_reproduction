"""CALM task and RL-Games player names backed by the migrated playback adapters."""

from dataclasses import dataclass
from pathlib import Path

import yaml
from rl_games.common.object_factory import ObjectFactory

from .fsm_policy import FsmPolicy
from .models import Policy
from .playback import Playback


@dataclass(frozen=True)
class PlaybackTask:
    player: str
    profiles: tuple[str, ...] = ()
    mode: str | None = None


TASKS = {
    "HumanoidAMPGetup": PlaybackTask(
        "calm", ("4090-amp-guard-00002500-full", "4090-amp-guard-00003250-full", "4090-amp-guard-00002500", "pretrained")
    ),
    "HumanoidHeadingConditioned": PlaybackTask(
        "hrl", ("4090-published-llc-hlc1200", "pretrained", "4090-llc1400-hlc150"), "heading-conditioned"
    ),
    "HumanoidHeading": PlaybackTask("hrl", ("heading-local-00000003",), "heading"),
    "HumanoidLocation": PlaybackTask("hrl", ("location-local-00000002",), "location"),
    "HumanoidReach": PlaybackTask("hrl", ("reach-local-00000002",), "reach"),
    "HumanoidStrike": PlaybackTask("hrl", ("strike-local-00000002",), "strike"),
    "HumanoidBlock": PlaybackTask("hrl", ("block-local-00000002",), "block"),
    "HumanoidLocationFSM": PlaybackTask("hrl_fsm", mode="location"),
    "HumanoidStrikeFSM": PlaybackTask("hrl_fsm", mode="strike"),
}


PLAYERS = ObjectFactory()
PLAYERS.register_builder("calm", Playback)
PLAYERS.register_builder("hrl", lambda **kwargs: Playback(hierarchical=True, **kwargs))
PLAYERS.register_builder("hrl_fsm", FsmPolicy)
PLAYERS.register_builder("amp", lambda **kwargs: Policy(level="amp", **kwargs))


def profile_paths(project: Path, task: str) -> tuple[Path, ...]:
    """Offer presets whose referenced assets and policy weights exist locally."""
    spec = TASKS[task]
    available = []
    for name in spec.profiles:
        path = project / "playback" / f"{name}.yaml"
        if not path.is_file():
            continue
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        fields = ["humanoid", "motion", "llc_config", "llc_checkpoint"]
        if spec.player == "hrl":
            fields.extend(("hlc_config", "hlc_checkpoint"))
        if all(key in config and (path.parent / config[key]).is_file() for key in fields):
            available.append(path)
    return tuple(available)


def scene_task_builder(mode, *, fsm=False):
    """Select the original OvPhysX scene for scene-dependent inference."""
    if fsm:
        from calm_isaaclab.environments.digital_human.humanoid_fsm import (
            HumanoidLocationFsmEnv, HumanoidStrikeFsmEnv, make_location_fsm_cfg, make_strike_fsm_cfg,
        )

        return {
            "location": (make_location_fsm_cfg, HumanoidLocationFsmEnv),
            "strike": (make_strike_fsm_cfg, HumanoidStrikeFsmEnv),
        }[mode]
    from calm_isaaclab.environments.digital_human.humanoid_block import HumanoidBlockEnv, make_block_cfg
    from calm_isaaclab.environments.digital_human.humanoid_strike import HumanoidStrikeEnv, make_strike_cfg

    return {
        "block": (make_block_cfg, HumanoidBlockEnv),
        "strike": (make_strike_cfg, HumanoidStrikeEnv),
    }[mode]
