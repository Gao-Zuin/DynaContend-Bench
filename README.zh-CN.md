# DynaContend-Bench：不可约多智能体动态争用基准、反事实自进化与多角色联合权重后训练

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

**DynaContend-Bench** 聚焦于 **3–5 年内不易被单模型 Scaling Law 吞噬的多智能体协作硬骨头**：严格信息孤岛（Hidden Profile）、程序化上下文完整性隐私边界（Contextual Integrity / PII）、稀缺专家排他争用与显式切换代价（`switch_cost` + EDF 硬截止期）、三组级联优先级反转（Priority Inversion）、混合动机夸大申诉核验（`VERIFY_CLAIM`）以及动态成员离线/替补入队（`MEMBER_OFFLINE` / `MEMBER_JOIN`）。

仓库完整沉淀了从 **Phase 1 到 Phase 5** 的科研演进链路，核心旗舰成果为 **Phase 5 `DynaContend-Bench`**（3 大真实域 × 3 争用层级 × 3 通信拓扑，严格切分 **18 Train / 18 Held-Out Test**）、**冲击点确定性反事实因果归因**、**文本级反事实自进化（`CF-SelfEvo`）** 与 **真实权重级多角色联合后训练（`CF-JointLoRA`）**。

---

## 核心实证结果（324 局严格未见 Held-Out Test，零测试泄漏）

| 实验臂（Held-Out Test） | `Siloed_3Hop` Strict% (Util%) | `Prewired_Bridge` Strict% (Util%) | `Flat_Broadcast` Strict% (Util%) | 全局 Strict% | 全局 Util% | Privacy Leak% | ExecErr% | Bridge `Util/1kD` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fog-of-War Oracle** | 83.3% (88.9%) | **100.0% (100.0%)** | 100.0% (100.0%) | 94.4% | 96.3% | **0.0%** | 0.0% | — |
| `Qwen3-4B Base` (N=54) | 38.9% (48.0%) | 27.8% (39.7%) | 22.2% (38.2%) | 29.6% | 42.0% | 1.9% | 4.9% | 3.62 |
| **`Qwen3-4B CF-JointLoRA`** (N=54) | **50.0% (68.9%)** | **55.6% (73.4%)** | **33.3% (55.5%)** | **46.3%** | **65.9%** | **0.0%** | **0.6%** | **12.49** |
| `Qwen3-8B Zero-Shot` (N=108) | 66.7% (82.2%) | 52.8% (82.3%) | **94.4% (98.3%)** | 71.3% | 87.6% | 3.7% | 27.0% | 10.83 |
| **`Qwen3-8B CF-SelfEvo`** (N=108) | **80.6% (87.9%)** | **66.7%** (78.5%) | 72.2% (78.8%) *(OOD)* | **73.1%** | 81.7% | **0.9%** | 23.2% | 10.83 |

### 关键科学结论
1. **多角色联合权重训练（`CF-JointLoRA 4B`）全面正增益，半参数追平零样本 8B**：严格仅用 18 个 Train 场景训练 `33.03M` 纯 PyTorch LoRA 参数（Joint SFT + 反事实加权 DPO），在 54 局未见测试集上三拓扑全升（Strict `+16.7 pp`, Exact McNemar `p=0.0352`；Util `+23.9 pp`, Bootstrap `p=0.0004`）；`Prewired_Bridge` 严通关率翻倍至 `55.6%`（追平 8B 零样本），信息效率跃升 **3.45×**（`12.49 Util/1kD` 反超 8B），全 54 局隐私泄露 **`0.0%`**，并在 `CrossOrgTriage L2`（`83.3%`）与 `SupplyNegotiate L2`（`83.3%`）大幅反超 8B（`50.0%`）。
2. **纯文本自进化（`CF-SelfEvo 8B`）呈现“结构内显著增益 + OOD 拓扑退化”**：在进化覆盖的结构化拓扑（`Siloed + Bridge`）显著提升 **`+13.9 pp`**（`p=0.0129`）并将 `Bridge` 隐私泄露清零，但在未见 OOD 拓扑 `Flat_Broadcast` 上发生 **`-22.2 pp` 显著退化**（`p=0.0386`）。
3. **跨尺度拓扑反转（4B vs 8B）**：`8B` 在 `Flat_Broadcast` 最高（`94.4%`），而 `4B Base` 在 `Flat_Broadcast` 下因每局 **217 次**广播投递淹没注意力跌成最差（`22.2%`）。
4. **逐条轨迹逻辑推演诚实暴露离线训练边界**：在 `CF-JointLoRA 4B` 习得 L2 EDF 抢占的同时，逐帧分析抓出两类新型离线微调病灶——L3 循环阻塞下的**「礼貌中继活锁（Polite-Relay Livelock）」**与 Flat L1 双同构专家下的**「旁观者扩散（Bystander Diffusion）」**，明确指向 On-Policy Multi-Agent GRPO / DAgger 下一阶段方向。

---

## 完整研究报告与导航

- **Phase 5 旗舰完整报告**：[`docs/reports_zh/11_phase5_dynacontend_selfevo_and_joint_lora_report.md`](docs/reports_zh/11_phase5_dynacontend_selfevo_and_joint_lora_report.md)
- **Phase 4 野火接口全量排雷、24 局纯净重测与 6 类纯逻辑推演**：[`docs/reports_zh/10_phase4_interface_fixes_and_line_by_line_deduction.md`](docs/reports_zh/10_phase4_interface_fixes_and_line_by_line_deduction.md)
- **全部 01–11 份中文归档报告索引**：[`docs/reports_zh/README.md`](docs/reports_zh/README.md)
- **Phase 1–3 英文综合报告**：[`docs/RESEARCH_REPORT_PHASES_1_TO_3.md`](docs/RESEARCH_REPORT_PHASES_1_TO_3.md)
- **Phase 5 可复用 JSONL 数据集说明**：[`dynacontend_bench/dataset/README.md`](dynacontend_bench/dataset/README.md)

快速运行验证与复现命令请直接参考英文主 [`README.md`](README.md)。
