# DynaContend-Bench：不可约多智能体动态争用基准、前沿 Scaling-Law 边界与可迁移联合 LoRA 后训练（v3 严谨审计版）

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b> | <a href="CHANGELOG.md">更新日志</a>
</p>

**DynaContend-Bench** 聚焦于**单模型 Scaling Law 难以自然消除的多智能体结构性协作壁垒**，覆盖 **3 个结构真正异构的协作领域**（`IncidentContend`、`PrivacyTriage`、`AdversarialBroker`，严格切分 **18 Train / 18 Held-Out Test**）、**100% 未见第 4 迁移领域 `OrbitalOps`**，以及 **双射程序化标识符随机重命名（`seed != 42`）**。

**v3 严谨度全面硬化**（全量去策略剧透、双层字面+语义上下文隐私审计、否定词防护多跳 ACK、`already_verified` 显式反馈、彻底消除 `seed` 伪重复），全部场景在 `<0.25s` 内通过 **14 项单元测试与 6 项严格数学门控**（标准 `s42` 与随机重命名 `s137` 均 100% 通过）。

<p align="center">
  <img src="figures/fig19_phase5_v3_scaling_lodo_and_rigor.png" width="96%" alt="v3 Scaling-Law 边界、抗记忆化泛化与思考预算权衡"/>
</p>

---

## 核心实证结果（641 局纯净 v3 轨迹，严格独立 `N=54` 零伪重复）

### 1. 标准 Held-Out Test（`seed=42`, `N=54` 独立场景，零剧透）

| 实验臂（Held-Out `s42`） | `Siloed_3Hop` Strict% (Util%) | `Prewired_Bridge` Strict% (Util%) | `Flat_Broadcast` Strict% (Util%) | 全局 Strict% | 全局 Util% | Privacy Leak% | ExecEr% | ParseFail% | AvgCT | Bridge `Util/1kD` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fog-of-War Oracle** | **100.0% (100.0%)** | **100.0% (100.0%)** | **100.0% (100.0%)** | **100.0%** | **100.0%** | **0.0%** | **0.0%** | 0.0% | — | — |
| `Qwen3-4B Base` (N=54) | 33.3% (39.0%) | 22.2% (42.3%) | 11.1% (22.6%) | 22.2% | 34.6% | 0.0% | 1.5% | 0.3% | 40.9 | 3.27 |
| `Qwen3-8B Thinking` (N=54, 1k cap) | 33.3% (44.4%) | 33.3% (56.8%) | 27.8% (47.5%) | 31.5% | 49.5% | 11.1% | 1.8% | *30.6%* | 829.3 | 25.44 |
| `Qwen3-8B Zero-Shot` (N=54) | 33.3% (56.3%) | 50.0% (72.4%) | 77.8% (84.6%) | 53.7% | 71.1% | 14.8% | 7.0% | 0.1% | 46.8 | 7.94 |
| `Qwen3-8B CF-SelfEvo v3` (N=54) | 44.4% (59.0%) | 77.8% (88.9%) | 72.2% (86.5%) | 64.8% | 78.1% | 9.3% | 7.0% | 0.0% | 47.5 | 11.07 |
| `DeepSeek-Flash` (前沿, N=54) | 44.4% (55.5%) | 88.9% (92.7%) | 88.9% (90.3%) | 74.1% | 79.5% | **0.0%** | **0.6%** | *16.1%* | 547.1 | 37.84 |
| `DeepSeek-V4-Pro`* (旗舰, N=29) | **44.4% (58.9%)** *(18/18)* | **100.0% (99.3%)** *(11/18)* | — | — | — | **0.0%** | **0.1%** | *22.0%* | 663.6 | 47.27 |
| **`Qwen3-4B LODO (3-Fold)`** (N=54, **0% 目标域**) | **83.3% (85.8%)** | **100.0% (99.2%)** | **100.0% (99.1%)** | **94.4%** | **94.7%** | **0.0%** | 2.7% | **0.0%** | **44.8** | 23.88 |
| **`Qwen3-4B Balanced-SFT v3`** (N=54) | **100.0% (98.9%)** | **100.0% (98.9%)** | **100.0% (98.9%)** | **100.0%** | **98.9%** | **0.0%** | 2.3% | **0.0%** | **44.5** | **29.97** |

### 2. 三重抗记忆化与真 OOD 零样本迁移验证（0% 目标域 / 0% 标识符重叠）

- **完整 3 折留一域（LODO, N=54）**：**`51/54 = 94.4%`、`0.0%` 隐私泄露**（`IncidentContend 100%` / `PrivacyTriage 83.3%` / `AdversarialBroker 100%`——即使训练集中 **`VERIFY_CLAIM` 为 0 条**仍全满通关），显著反超前沿 `DeepSeek-Flash` **`+20.4 pp`**（Exact McNemar `p=0.00098`），在 `Siloed_3Hop` 上反超 **`+38.9 pp`**（`p=0.0156`）。
- **100% 标识符随机重命名压力测试（`s137`, N=54）**：`4B Base` 跌至 `5.6%`、`8B Zero-Shot` 为 `57.4%`，而仅在 `s42` 训练的 `4B Balanced-SFT v3` 依然达成 **`87.0%`（47/54, `0.0%` 泄露，`Bridge 100% / Flat 100% / Silo 61.1%`）**（`p=3.05e-05` vs 8B）。
- **第 4 全新未见域 `OrbitalOps`**：`4B Base 0.0%` / `8B ZS 50.0%` / `DeepSeek-Flash 75.0%` / **`4B SFT v3 100.0% (s42) & 83.3% (s137)`**（`0.0%` 泄露、`0.0%` 报错）。
- **精准刻画 Scaling-Law 边界与思考预算陷阱**：前沿模型可清零语法报错与语义隐私泄露、将 `Bridge` 拉升至 `89–100%`，但在 `Siloed_3Hop` 多跳孤岛下停滞在 **`44.4%`**（`Flash` 到 `V4-Pro` `+0.0 pp`）；且 `1,024`-token 单步预算下推理模型出现 `16.1%–30.6%` 思考链截断，而 4B 联合权重训练仅需 `44.5` tokens/步即实现零截断与近满通。

---

## 完整研究报告与导航

- **v3 严谨度审计、前沿 Scaling-Law 与 3 折 LODO 完整报告**：[`docs/reports_zh/13_phase5_v3_scaling_lodo_and_rigor_audit_report.md`](docs/reports_zh/13_phase5_v3_scaling_lodo_and_rigor_audit_report.md)
- **v2 红队修复与第 4 未见领域迁移报告**：[`docs/reports_zh/12_phase5_v2_redteam_fixes_and_ood_transfer_report.md`](docs/reports_zh/12_phase5_v2_redteam_fixes_and_ood_transfer_report.md)
- **版本治理与红队迭代日志**：[`CHANGELOG.md`](CHANGELOG.md)
- **全部 01–13 份中文归档报告索引**：[`docs/reports_zh/README.md`](docs/reports_zh/README.md)
- **Phase 1–3 英文综合报告**：[`docs/RESEARCH_REPORT_PHASES_1_TO_3.md`](docs/RESEARCH_REPORT_PHASES_1_TO_3.md)

快速运行验证与复现命令请参考英文主 [`README.md`](README.md)。
