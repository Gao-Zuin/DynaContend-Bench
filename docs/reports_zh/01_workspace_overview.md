# 工作区环境梳理（`/data/gzy/selfevolve`）

日期：2026-11-22

## 1. 目录与仓库定位
- `README.md` / `DIRECTORY_GUIDE.zh-CN.md`：总入口与详细导航。
- `CREW/`：活动开发与运行工作区，含 Python 算法源码 `CREW/ORCH/crew-algorithms/crew_algorithms/wildfire_alg/`、Unity 源码 `CREW/WILDFIRE-ORCH/`、Linux Server 构建、独立 Conda 环境 `CREW/.conda/crew-orch`、运行/验证脚本 `CREW/scripts/`、测试 `CREW/tests/`、研究记录 `CREW/research/` 与实验产物 `CREW/benchmark_runs/`。
- `CREW-dynamic-collaboration-benchmark/`：对外整理的 overlay 源码包、任务定义与精选证据仓库。
- `crew-orch-dynamic-hypergraph/`：较早时期的源码与研究快照。
- 根目录其余目录（`CommCP/`、`DGM/`、`TrajWiki/`、`MinecraftCollabEvolve/`、`benchmarks/smacv2/`、`benchmarks/CoCoBench/`）为独立工程或对照参考库。
- 数据盘 `/data1/gzy/ORCH/result/`：存有官方 ORCH 论文（`arXiv:2609.11737v2`）完整解压的 8,875 条多智能体轨迹（约 269 GiB），覆盖 8 大模型家族 × 5 大主流 MAS 架构 × 25 个任务。

## 2. 既有研究主线与核心架构
- **核心问题**：真实动态需求变化（新增火点、新增待救平民、火线逼近期限）或执行者状态变化（直升机/无人机失效），在有限人数、异构职业能力与资源占用下，协作组织（固定组织 `fixed` 仅改派任务 vs 动态组织 `adaptive` 允许改成员关系与路由）如何推进新旧目标。
- **算法与组织路线**：主路径为 `Embodied` → `TaskRuntimeBridge` → `SoftTaskGraph + SoftTaskPolicy`（入口 `CREW_HYPERGRAPH_ARM=HT`，逐级汇报协议 `HT-R2`），支持多成员重叠但单一 `active` 超边，并区分信息入口 `OrganizerDirect` 与 `WorkerReport`。
- **遥测与评价体系**：通过 Mono.Cecil 注入只读 C# 实体遥测（`CREW/scripts/entity_telemetry/`），按对象（`civilian:N`、`firefighter:id`）与事件批次追踪发现、携带、接管、交付、损失与原生计数一致性。

## 3. 截至 2026-11-18 的历史状态
1. **轨迹分析**：定位了“事实保存 → 事实采用 → 计划可行性 → 责任落实 → 后置确认”的链路断点；最近一轮 Qwen 轨迹审阅定位并修复了浮点坐标解析缺陷（`int('16.0')` 报错回退原地等待）。
2. **精简任务集与规则验证**：6 族共 56 配置（`Focused` 12、`Combined` 12、`Composite` 4、`Scenarios` 12、`FireNearCivilians` 12、`TransportHandoff` 4）在世界种子 `42` 下全部通过无 LLM 规则参考策略验证。
