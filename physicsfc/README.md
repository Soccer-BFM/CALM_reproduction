# Headless PhysicsFC on Isaac Lab and UniLab

The two runtime adapters use the original 28-action AMP humanoid, CALM low-level controller,
and move, dribble, trap, and kick skills. Task observations, rewards, episode logic, and the
conditional adversarial learner are shared with the original PhysicsFC implementation.

## Environments

Use separate environments for the two simulators.

- Isaac Lab **2.3.2** with Isaac Sim **5.1**. Follow the Isaac Lab installation and run
  the examples below with its Python. Use RL-Games 1.6.5 for checkpoint playback and
  training. [Isaac Gym migration guide](https://docs.nvidia.com/isaaclab/2.3/migration-guides/from-isaac-gym-envs)
- UniLab **1.7.0** with UniSim **2.11.1**, MuJoCo **4.1.0**, and RL-Games **1.6.5**.
  Install a PyTorch build for your device first. PyTorch 2.11.0+cu130 and Python 3.12
  were used for local UniLab verification.
  [UniLab migration guide](https://unilabsim.github.io/UniLab-doc/en/3-deployment/3-framework_migration/1-from_isaac_lab.html)

```sh
python -m pip install 'unilab[mujoco]==1.7.0' 'unisim-core==2.11.1' 'rl-games==1.6.5' imageio imageio-ffmpeg
```

Isaac Lab builds a USD articulation from the original MJCF and preserves link and
action ordering explicitly. UniLab registers the tasks as `TorchEnv` environments on
the MuJoCo backend. It converts spherical joint coordinates to and from MuJoCo's
three hinges and uses a smaller physics step at the same control frequency. Contact
between links of the same character is disabled as in the Isaac Gym task. UniLab
converts the original ball's linear and angular damping rates to separate force
and torque coefficients and approximates ball restitution with compliant contacts.
Contact response differs between the two physics solvers.
Use task-specific metrics to compare playing performance across the two backends.

## Motion data and checkpoints

The original soccer manifests are under `blackhole/motions/`. For example,
`soccer_90.yaml` lists the clip paths and sampling weights for 90 Poselib
`.npy` motions. Clip paths are resolved relative to the manifest. The AA Soccer
animation pack or its retargeted clips must be supplied locally. The checkpoint
download contains network weights and normalization state.
[PhysicsFC source and motion retargeting](https://github.com/dongdong2222/PhysicsFC#motion-retargeting)

Use the original AMP skeleton, Z-up space, and original clip FPS. CALM uses
motion frames and manifest sampling weights. Per-frame skill labels are unnecessary
for the original low-level training recipe. The high-level policies use simulated
football objectives. Trap training also requires an STI state file produced by the
original pipeline.

The supplied T2 CSVs describe a separate 25-joint robot. The headerless rows hold
root translation, XYZW quaternion, and joint angles. They have no timestamps or ball
state. Validate all files and record selected clips with the matching URDF:

```sh
MUJOCO_GL=egl python -m physicsfc.inspect_t2 \
  --dataset datasets/motphys_t2 --urdf /path/to/T2_v1p2_25dof.urdf \
  --clip adjust_large_steps_sprint_loop.csv --fps 30 \
  --output playback/t2_review.mp4
```

The `--fps` option controls the recording cadence. Obtain the capture or export FPS
from the source before using these motions as time-based references.

## Verify or record

Check the original reference motions before training. The inspection checks every
clip against the AMP skeleton and reports its native FPS, frame count, and root
height range. Use trusted Poselib files because the upstream format uses NumPy
object arrays. With an output directory, the same command replays poses offscreen
through UniLab using the original model and recorded cadence.

```sh
MUJOCO_GL=egl python -m physicsfc.inspect_amp --motion blackhole/motions/soccer_90.yaml \
  --clip 1 --output-dir playback/soccer_reference
```

Repeat `--clip` for selected manifest rows, omit it to record all clips, or omit
`--output-dir` to inspect the data without opening a simulator.

From the project root, set `MOTION` to a Poselib motion or weighted manifest.
For interface checks, the AMP running clip in NVlabs/CALM is compatible with the
original skeleton.

```sh
python -m physicsfc.check_rollout --backend unilab --device cpu --skill dribble --motion "$MOTION"
python -m physicsfc.check_rollout --backend isaaclab --device cuda:0 --skill dribble --motion "$MOTION"
```

Replace `dribble` with `llc`, `move`, `trap`, or `kick` to check the other environments.
These checks exercise contact signals, episode limits, selective reset, and finite
observations, rewards and motion history. Ball tasks also check linear and angular
damping during free flight and rebound from a 0.75 m drop.

For pretrained policy playback, place the official low-level and skill weights under
`calm/calm_exp/checkpoints/`. The fixture motion supplies the environment's reference
motion setup. During high-level playback the skill network supplies the latent code to
the pretrained low-level network.

```sh
MUJOCO_GL=egl python -m physicsfc.play --skill dribble --motion "$MOTION" \
  --llc-checkpoint calm/calm_exp/checkpoints/llc/default.pth \
  --checkpoint calm/calm_exp/checkpoints/dribble/default.pth \
  --output playback/dribble.mp4
```

The same command supports `--backend isaaclab --device cuda:0` for scalar playback
checks in Isaac Lab. MP4 recording uses the UniLab/MuJoCo runtime.

## Training queue

Use the actual football motion manifest for LLC training. Invoke the queue once per
training job. It checks input paths, waits for the selected GPU to have no compute
processes and enough free memory, runs a one-epoch smoke in a temporary directory,
and removes the smoke output before starting training. The supplied local data,
checkpoints, and playback outputs are ignored by Git.

```sh
PHYSICSFC_PYTHON=/path/to/unilab/bin/python tools/queue_physicsfc.sh \
  --skill llc --motion blackhole/motions/soccer_90.yaml --num-envs 64 \
  --output runs/physicsfc
```

Set `PHYSICSFC_GPU` or `PHYSICSFC_MIN_FREE_MIB` to override GPU 0 or the default
8192 MiB free-memory threshold. For subsequent skill training, pass the trained
LLC via `--llc-checkpoint`. Supply `--sti-file` for trap training.
`python -m physicsfc.train --validate-only` with the same job arguments checks
the required paths without starting a simulator.
