# `agy_outputs` 目录索引

工作区路径：`/data/gzy/selfevolve/agy_outputs/`  
记录日期：2026-11-23

本目录归档了本轮对话中关于 CREW/ORCH 研究方向评估、自主科研全流程与实证结果、Benchmark 化蓝图以及核心评测方法论的整理文档：

| 文件 | 内容摘要 |
|---|---|
| [01_workspace_overview.md](01_workspace_overview.md) | `/data/gzy/selfevolve` 工作区结构、CREW/ORCH 架构与截至 2026-11-18 的历史状态梳理 |
| [02_research_taste_and_direction_critique.md](02_research_taste_and_direction_critique.md) | 科研 taste 与方向评判：对旧路线与 Codex 转向方案的批判、三条高辨识度方向对比 |
| [03_autonomous_research_walkthrough_and_benchmark_blueprint.md](03_autonomous_research_walkthrough_and_benchmark_blueprint.md) | 自主科研全流程复盘（Phase 1 ORCH 8,875 局审计 + Phase 2/3 `IncidentOps-Bench` 288 局跨尺度对照）及顶会 Benchmark 精细打磨蓝图 |
| [04_qa_methodology_explanations.md](04_qa_methodology_explanations.md) | 核心方法与概念详解：管理认知过自信、中断承诺崩塌、800 局同局坐标 100 次随机置换空对照、策略翻转（Decision Flip） |
| [05_related_work_and_positioning.md](05_related_work_and_positioning.md) | 2025–2026 相关工作调研与“求同存异”定位分析（MAST / MultiAgentBench / InterruptBench / ITBench / AIOpsLab / Blackboard 等） |
| [06_stratified_causal_lift_audit_correction.md](06_stratified_causal_lift_audit_correction.md) | Phase 1F 修正记录：剥离自报坐标与广播分母稀释后的 800 局分层因果置换检验结果与严谨结论修订 |
| [07_embodiedsync_bench_design_and_proofs.md](07_embodiedsync_bench_design_and_proofs.md) | Phase 3 自主科研成果：`EmbodiedSync-Bench` 5 大物理不可约空间具身任务家族、1,050 局数学验证证明与 `0%` 解析失败实机对照 |
| [08_phase4_fulltrace_benchmark_and_dataset_report.md](08_phase4_fulltrace_benchmark_and_dataset_report.md) | **Phase 4 深度推进成果**：44 任务 Linter 质量审计闭环、去混杂 5 臂 × 3 种子（120 局）统计与信息密度、冲击点确定性反事实分叉归因、非对称思考 A/B（`none`/`org`/`all` 24 局）、4 实例逐帧取证与 **144 局多层级 JSONL 轨迹数据集** |
| [09_handoff_irreducible_decentralization_mas.md](09_handoff_irreducible_decentralization_mas.md) | **新方向独立会话交接文档**：不可中心化多智能体协作（CI / 多方隐私计算 / 隐藏档案集体推理 / 神经-密码混合协议与本地 RL 后训练）背景约束、2024–2026 文献版图与候选方向 |
| [10_phase4_interface_fixes_and_line_by_line_deduction.md](10_phase4_interface_fixes_and_line_by_line_deduction.md) | **Phase 4 全量接口/提示词排雷、24 局纯净桥接重测与逐条逻辑推演**：修复组级定向/契约盲区/状态记忆后验证 `Prewired_Bridge` 严格帕累托支配，并逐条推演并全局量化 6 类纯逻辑协调失误 |
| [11_phase5_dynacontend_selfevo_and_joint_lora_report.md](11_phase5_dynacontend_selfevo_and_joint_lora_report.md) | **Phase 5 v1 `DynaContend-Bench` + `CF-SelfEvo` + `CF-JointLoRA` 初始科研报告** |
| [12_phase5_v2_redteam_fixes_and_ood_transfer_report.md](12_phase5_v2_redteam_fixes_and_ood_transfer_report.md) | **Phase 5 v2 红队自审逐项修复、6 项严苛门控、378 局异构基准对比、Step 级损失曲线（fig18）与 100% 未见第 4 域 `OrbitalOps` 零样本迁移（4B 91.7% 反超 8B 41.7%）** |
| [13_phase5_v3_scaling_lodo_and_rigor_audit_report.md](13_phase5_v3_scaling_lodo_and_rigor_audit_report.md) | **Phase 5 v3 严谨度审计、前沿 Scaling-Law 边界、3 折 LODO 与程序化重命名泛化报告**：消除 `seed` 伪重复、语义隐私审计、去剧透警报、`DeepSeek-Flash/V4-Pro` 与 `Qwen3-8B-Thinking` 实测、3 折留一域 LODO（`94.4%`）与 `s137` 100% 随机重命名压测（`87.0%`） |
| [14_ops_benchmark_retrospective_and_lessons.md](14_ops_benchmark_retrospective_and_lessons.md) | **互联网运维 / 抽象动态争用基准复盘与反思**：总结已验证的 4 大可复用工程底座与 4 条核心科学结论，剖析小规模广播无代价、`WORKER` 空心化与物理不可替代性不足等局部缺陷，提炼面向动态超图主线深化的 4 条修补准则 |

## 关联完整实验代码、数据与图表

- 基准迭代与红队治理日志：[CHANGELOG.md](../../CHANGELOG.md)
- 英文综合科研报告（Phases 1–3）：[RESEARCH_REPORT_PHASES_1_TO_3.md](../RESEARCH_REPORT_PHASES_1_TO_3.md)
- Phase 1（8,875 局 ORCH 全量审计）：[`../../benchmarks/phase1_orch_audit/`](../../benchmarks/phase1_orch_audit/)
- Phase 2（`IncidentOps-Bench`）：[`../../benchmarks/phase2_incidentops/`](../../benchmarks/phase2_incidentops/)
- Phase 3（`EmbodiedSync-Bench`）：[`../../benchmarks/phase3_embodied_sync/`](../../benchmarks/phase3_embodied_sync/)
- Phase 4（动态野火多智能体基准与接口排雷）：[`../../benchmarks/phase4_wildfire_dynamic_org/`](../../benchmarks/phase4_wildfire_dynamic_org/)
- Phase 5（旗舰 `DynaContend-Bench` v3 与 641 局 JSONL 数据集）：[`../../dynacontend_bench/`](../../dynacontend_bench/) 及 [`../../dynacontend_bench/dataset/`](../../dynacontend_bench/dataset/)
- 论文级高清配图（Figs 1–19）：[`../../figures/`](../../figures/)
