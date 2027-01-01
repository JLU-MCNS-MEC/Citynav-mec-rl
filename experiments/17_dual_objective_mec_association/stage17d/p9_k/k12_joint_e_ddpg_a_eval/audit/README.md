# Stage0/Stage1 audit outputs
- ddpg_a_model_audit.md — 模型/来源/结构审计
- ddpg_a_effective_config.json — 训练有效配置副本（含源SHA256）
- ddpg_a_action_mapping_audit.json — 确定性动作映射与禁止项审计
- checkpoint_inventory.csv / checkpoint_manifest_ddpg_a.json — 6个候选checkpoint + last.pt 记录
- config_comparison_with_original_ddpg.json — 与原始DDPG配置/结构对比
- ddpg_a_deterministic_action_test.json — 确定性动作/维度/strict-load/源码一致性/真实smoke汇总
- ddpg_a_resource_index_test.json — 候选MEC条件资源索引测试
- ddpg_a_smoke_test.md / ddpg_a_smoke_real_env.json — Smoke Test隔离记录
