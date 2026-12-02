# DynaContend-Bench：三动态扰动下的不可约多智能体协作基准

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b> | <a href="CHANGELOG.md">更新日志</a>
</p>

**DynaContend-Bench** 是一个经过严格数学门控的多智能体协作基准，聚焦于**运行期三类正交动态扰动（Triple-Dynamic Perturbations）与组织通信拓扑交互所诱发的不可约协作壁垒**：

1. **`DynamicTask`（动态任务注入与抢占争用）**：运行期突发 `SPAWN_TASK`，触发带切换代价（`switch_cost=1`）的跨组双边抢占与三组**优先级反转（Priority Inversion, `L3`）**。
2. **`DynamicReq`（动态需求升级与声明核验）**：运行期触发 `PRIORITY_ESCALATION`，在**战争迷雾（Fog-of-War）**下收紧既有任务截止期、抬升违约罚金并追加依赖线索/ACK 要求，同时在 `L2 v1/v3` 与 `L3` 中嵌套必须经由 `VERIFY_CLAIM` 识破的**过度升级陷阱**。
3. **`DynamicAgent`（动态人员变动与三动态复合冲击）**：运行期发生 `MEMBER_OFFLINE` + `MEMBER_JOIN` 断层交接（`L1/L2`），并在 `L3` 构成**三动态同时爆发（Compound Triple-Dynamic：`PRIORITY_ESCALATION` + `SPAWN_TASK` + `MEMBER_OFFLINE/JOIN`）**。

基准包含 **36 个核心场景**（`3 类动态扰动 × 3 难度层级 × 4 变体`，严格切分 **18 Train `v0/v1` / 18 Held-Out Test `v2/v3`**）、**第 4 全新未见迁移域 `OrbitalOps`（4 个纯净三动态场景）**、**3 种可控组织拓扑**（`Siloed_3Hop`、`Prewired_Bridge_1Hop`、`Flat_Broadcast`）、**双射程序化标识符随机重命名（`seed != 42`）**，以及**冲击点确定性反事实分叉归因（Shock-Point Counterfactual Fork-and-Replay）**。

> [!NOTE]
> **v4.0 主线重构说明（2026-12-02）**：为消除多支线发散，v4.0 已剥离 v3 中的隐私合规支线，全面接通 `PRIORITY_ESCALATION` 战争迷雾传播，使全部场景、指标与归因聚焦于纯粹的 **三动态扰动 × 组织拓扑** 主线。新基准的 12 项单元测试与 5 项数学门控已 100% 通过；新基准上的大模型实测轨迹待运行（`runs_triple_dynamic/`），而此前 v3（含隐私支线）的 641 局审计结果完整归档于 [`dynacontend_bench/results/`](dynacontend_bench/results/) 与 [`dynacontend_bench/dataset/`](dynacontend_bench/dataset/)。

---

## 数学门控与确定性验证状态（v4.0 纯净三动态套件 — `<0.20s` 全部通过）

| 门控 / 测试集 | 数学证明含义 | v4.0 三动态验证结果 |
|---|---|---:|
| **单元测试（`test_phase5.py`）** | `PRIORITY_ESCALATION` 迷雾传播、无通信/FIFO/免核验归零、否定词防护 ACK、`already_verified`、`s137` 零重叠重命名、零剧透、零隐私字段 | **`12/12` PASS** |
| **[Gate 1] 战争迷雾桥接参考策略（`s42` + `s137`）** | 全部标准与随机重命名场景在局部可观测下严格可解 | **`72/72` (`100.0%`)** |
| **[Gate 2] 三跳孤岛参考策略（多跳 ACK 接力）** | 全部场景在 `Siloed_3Hop` 拓扑下经多跳接力仍严格可解 | **`36/36` (`100.0%`)** |
| **[Gate 3] 无通信基线（`L2/L3`）** | 证明跨智能体通信严格不可约 | **`0/24` (`0.0%`)** |
| **[Gate 4] 朴素非抢占 FIFO（`L2/L3`）** | 证明静态非抢占排程必败，必须动态中断与重排 | **`0/24` (`0.0%`)** |
| **[Gate 5] 禁用 `VERIFY_CLAIM` 的 EDF 策略** | 证明过度升级陷阱不可绕过，必须主动核验 | **`0/6` (`0.0%`)** |
| **第 4 未见域 `OrbitalOps`（`s42` & `s137`）** | 全部 4 个 OOD 场景（`DynTask`、`DynReq_Esc`、`DynReq_Verify`、`Compound_L3`）全门控通过 | **`8/8` (`100.0%`)** |

---

## 实证实验数据现状（严格区分 v4.0 新套件与 v3.0 历史归档）

### 1. 当前纯净三动态套件（v4.0, `bb2b059`）
- **确定性引擎与 5 项数学门控**：**100% 验证通过**（CPU `<0.20s`）。
- **大模型实时评测（`runs_triple_dynamic/`）**：**尚未运行（0 局）**，已就绪待执行（需与旧版含隐私数据严格隔离，不得混用）。

### 2. 历史归档：重构前 v3.0 多域审计（641 局，含隐私支线，不含 `PRIORITY_ESCALATION`）
> [!IMPORTANT]
> 下表为重构前 **v3.0 基准**（`IncidentContend`、`PrivacyTriage`、`AdversarialBroker`，含上下文隐私判罚）的归档实证数据，仅作历史参考与可迁移趋势佐证，**不可直接当作 v4.0 纯净三动态套件的评测结果引用**。

| 历史 v3 实验臂（Held-Out `s42`, `N=54`） | `Siloed_3Hop` Strict% | `Prewired_Bridge` Strict% | `Flat_Broadcast` Strict% | 全局 Strict% | Privacy Leak% | ParseFail% | AvgCT |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Fog-of-War 参考策略** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **0.0%** | 0.0% | — |
| `Qwen3-4B Base` (N=54) | 33.3% | 22.2% | 11.1% | 22.2% | 0.0% | 0.3% | 40.9 |
| `Qwen3-8B Thinking` (N=54, 1k cap) | 33.3% | 33.3% | 27.8% | 31.5% | 11.1% | *30.6%* | 829.3 |
| `Qwen3-8B Zero-Shot` (N=54) | 33.3% | 50.0% | 77.8% | 53.7% | 14.8% | 0.1% | 46.8 |
| `Qwen3-8B CF-SelfEvo v3` (N=54) | 44.4% | 77.8% | 72.2% | 64.8% | 9.3% | 0.0% | 47.5 |
| `DeepSeek-Flash` (前沿, N=54) | 44.4% | 88.9% | 88.9% | 74.1% | **0.0%** | *16.1%* | 547.1 |
| `DeepSeek-V4-Pro`* (旗舰, N=29) | **44.4%** *(18/18)* | **100.0%** *(11/18)* | — | — | **0.0%** | *22.0%* | 663.6 |
| `Qwen3-4B LODO (3-Fold)` (N=54, 0% 目标域) | **83.3%** | **100.0%** | **100.0%** | **94.4%** | **0.0%** | **0.0%** | 44.8 |
| `Qwen3-4B Balanced-SFT v3` (N=54) | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **0.0%** | **0.0%** | 44.5 |

*\*`DeepSeek-V4-Pro` 在余额耗尽（402）前完成了全部 18/18 `Siloed_3Hop` 与 11/18 `Prewired_Bridge_1Hop` 局。*

---

## 文档与研究报告导航

- **论文式连贯主线叙述（中文）**：[`docs/PAPER_NARRATIVE_ZH.md`](docs/PAPER_NARRATIVE_ZH.md)
- **历史 v3 严谨度审计、前沿 Scaling-Law 与 3 折 LODO 完整报告**：[`docs/reports_zh/13_phase5_v3_scaling_lodo_and_rigor_audit_report.md`](docs/reports_zh/13_phase5_v3_scaling_lodo_and_rigor_audit_report.md)
- **历史 v2 红队修复与第 4 未见领域迁移报告**：[`docs/reports_zh/12_phase5_v2_redteam_fixes_and_ood_transfer_report.md`](docs/reports_zh/12_phase5_v2_redteam_fixes_and_ood_transfer_report.md)
- **版本治理与红队迭代日志（v1 → v4）**：[`CHANGELOG.md`](CHANGELOG.md)
- **Phase 1–3 英文综合报告**：[`docs/RESEARCH_REPORT_PHASES_1_TO_3.md`](docs/RESEARCH_REPORT_PHASES_1_TO_3.md)

快速验证与运行命令请见英文主 [`README.md`](README.md)。
