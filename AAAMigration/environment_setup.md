# M1 · Isaac Lab 3.0 + OvPhysX

## 建立训练环境

训练和 M8 验收直接使用 Isaac Lab 3.0 的 `DirectRLEnv` 与 OvPhysX，无需安装 Isaac Gym。原版 CALM 源码、发布权重与原始资产用于对照。MuJoCo 仅用于 `sim2sim.py` 部署回放。[M8 评估](v1_evaluation.md) · [回放依赖](../playback/README.md#mujoco)

CALM 使用项目自己的 `.venv` 和 `uv.lock`。配套的 Isaac Lab checkout 放在同级的 `IsaacLab_release_3p0`。版本基线是发行分支 `release/3.0.0` 的 `0e073af84d22439a71dcbb5078d37e354673c058`。 [Isaac Lab 发行源码](https://github.com/isaac-sim/IsaacLab/tree/0e073af84d22439a71dcbb5078d37e354673c058)

在新的 Linux x86-64 工作区，从 `CALM_reproduction` 的父目录准备源码。已存在上述 checkout 的机器只需检查 commit。

```bash
git clone --branch release/3.0.0 https://github.com/isaac-sim/IsaacLab.git IsaacLab_release_3p0
git -C IsaacLab_release_3p0 checkout --detach 0e073af84d22439a71dcbb5078d37e354673c058
test "$(git -C IsaacLab_release_3p0 rev-parse HEAD)" = 0e073af84d22439a71dcbb5078d37e354673c058
cd CALM_reproduction
uv python install 3.12
uv sync --locked --inexact --extra ovphysx --extra rl-games --extra rerun --extra viser
```

`pyproject.toml` 以相对路径引用发行 checkout 的 Isaac Lab 包。RL-Games 固定在 Lab 发行配置指定的 fork 和 commit `5cf4f9ff07e9a01bbefd167cf19b6804b294b51c`。PyTorch 使用 CUDA 13 wheel。OvPhysX 的共享 actuator 适配器导入 Newton 基础包，因此环境保留基础包并关闭 Newton actuator 路径，物理运行时显式绑定 OvPhysX。 [官方安装指南](https://docs.nvidia.com/isaaclab/isaac-lab/installation) · [发行依赖声明](https://github.com/isaac-sim/IsaacLab/blob/0e073af84d22439a71dcbb5078d37e354673c058/pyproject.toml)

## 仿真配置

[ovphysx.yaml](../configs/simulation/ovphysx.yaml) 配置 CUDA 设备、步长、重力、可视化、GPU buffer 和 USD solver。默认在 `cuda:0` 上以 120 Hz 物理步进和 30 Hz 控制步进运行。控制周期沿用原版 CALM 配置，数字人动力学与稳定性由 OvPhysX 实测。

[OvPhysxSettings](../src/calm_isaaclab/simulation.py) 将 GPU 容量传入 `OvPhysxCfg`。任务子类在 `_setup_scene` 调用 `configure_physics_scene(self.sim.stage)`，由它在物理启动前写入 TGS 和 bounce threshold 0.2。保留 DirectRLEnv 的步进、重置和场景生命周期。

`visualizer` 可设为 `headless`、`rerun` 或 `viser`。Rerun/Viser 的 viewer 由 Isaac Lab 的图形数据适配器提供模型，物理步进由 OvPhysX 执行。两个 viewer extra 安装图形适配器读取 USD 所需的 `newton-usd-schemas`。配置入口拒绝 Kit，进入仿真使用 Isaac Lab 的 `launch_simulation` 验证进程的 runtime 组合。 [Isaac Lab 后端文档](https://docs.nvidia.com/isaaclab/3.0/concepts/physics-backends)

## 运行验证

从 `CALM_reproduction` 执行下列命令。`--no-sync` 使用上一步安装的环境和 extras。

```bash
uv run --no-sync python -c "import ovphysx.types; from isaaclab_ov.physics import OvPhysxCfg; print('OvPhysX OK')"
uv run --no-sync python -m pytest -q -s tests/ovphysx/test_smoke.py
```

smoke 用发行 checkout 自带的无外部依赖 articulation 测试资产和两种基础几何，实际运行四个并行环境。测试检查 PyTorch CUDA 核函数运行、Warp 设备、Isaac Lab DirectRLEnv 和 RL-Games wrapper、关节位置目标与刚体接触、GPU broadphase、配置的 USD 属性和 GPU 容量、headless，以及 Rerun/Viser 的无 Kit 启动配置。

## 本机验收

锁文件检查和 `OvPhysX OK` 导入检查通过。RTX 5070 Ti Laptop GPU 使用 Python 3.12.15、PyTorch 2.11.0+cu130、Warp 1.17.0、OvPhysX 0.6.4.72118723、OVStage 0.2.1.385922 和 RL-Games 1.6.1。四项 smoke 测试通过。四个环境运行 48 步后，1 kg 方块的竖向接触力均为 9.81 N。随后让单个环境超时，RL-Games 收到对应的 `done` / `time_outs`，原生 `DirectRLEnv` 自动将该环境的回合计数清零。

运行时发现 OVStage stage-cache 和可选 USD schema 警告。测试场景使用标准 USD 与 `physx:*` 属性。Rerun 0.47.0 与 Viser 1.1.1 已验证导入及无 Kit 配置。MuJoCo 回放依赖安装在 `playback/.deps`，由回放进程单独加载。[数字人评估](v1_evaluation.md) · [本机训练验收](local_acceptance.md#本机训练入口)
