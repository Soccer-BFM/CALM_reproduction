# CALM 迁移文档

- [环境配置](environment_setup.md)和[架构与里程碑](architecture_analysis.md)
- [依赖映射](dependency_mapping.md)、[Isaac Gym 到 Isaac Lab 的接口映射](isaacgym_to_isaaclab_mapping.md)和[迁移风险](migration_risks.md)
- [数字人仿真](digital_human.md)和[原版动作数据](motion_data.md)
- [训练和指标](calm_training.md)及[4090 训练记录](training_4090_todos.md)
- [本地验收](local_acceptance.md)、[完整评估](v1_evaluation.md)和[工作记录](project_status.md)

训练记录引用的 `runs/` 路径对应本地实验产物。历史回放 YAML 保留实验参数，使用时需要对应轮次的权重。[发布权重与运行入口](../README.md)
