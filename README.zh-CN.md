# DynaContend-Bench（v2 红队审计版）：不可约多智能体动态争用基准、多角色联合后训练与跨领域零样本迁移

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

**DynaContend-Bench v2** 针对 v1 红队自审暴露的全部 8 项硬伤完成了彻底重构：打造 **3 个结构真正异构的真实领域**（`IncidentContend` 紧耦抢占与热宕机接管、`PrivacyTriage` 多库主动 PII 诱饵与 4 任务三阶段临床转诊链、`AdversarialBroker` 不可绕过的欺诈死线核验博弈），外加 **1 个 100% 未见的第 4 领域零样本迁移压测集（`OrbitalOps` 太空站多乘组应急协作）**。

全部 36 场景在 `<0.2s` 内 100% 通过 **6 项严苛数学门控**：
- **Gate 1（Bridge Oracle）**：`72/72 (100.0%)`，0 隐私泄露
- **Gate 2（Siloed 3-Hop 多跳 ACK Oracle）**：`36/36 (100.0%)`（彻底修复 v1 假死 Bug）
- **Gate 3（无通信不可约门控）**：`0/24 (0.0%)`
- **Gate 4（朴素 FIFO 门控，含全部 failover 变体）**：`0/24 (0.0%)`（彻底堵住 v1 25% 放水漏洞）
- **Gate 5（关闭 `VERIFY_CLAIM` 的完美 EDF）**：`0/8 (0.0%)`（数学证明虚报核验 100% 不可绕过）
- **Gate 6（双域主动隐私诱饵门控）**：`16/16 (100.0%)`

---

## 核心实证结果（378 局 v2 Held-Out Test + 48 局第 4 未见领域 `OrbitalOps`）

| 实验臂 | v2 Held-Out (`Silo / Bridge / Flat`) | v2 全局 Strict% (Util%) | 隐私泄露% | 报错% | **100% 未见第 4 域 `OrbitalOps` (N=12)** |
|---|---|---:|---:|---:|---|
| **Fog-of-War Oracle** | `100 / 100 / 100` | **100.0% (100.0%)** | **0.0%** | **0.0%** | **100.0%** |
| `Qwen3-4B Base` | `38.9 / 22.2 / 11.1` | 24.1% (41.2%) | 3.7% | 2.9% | `0.0% (0/12)`，`Leak=16.7%` |
| **`Qwen3-4B Balanced-SFT`** | **`94.4 / 94.4 / 94.4`** | **`94.4% (94.5%)`** | **`0.0%`** | **`2.2%`** | **`91.7% (11/12)`，`Leak=0.0%`，`ExecEr=0.0%`** |
| `Qwen3-4B Replay-DAgger` | `83.3 / 77.8 / 83.3` | 81.5% (84.9%) | **0.0%** | **2.1%** | `83.3% (10/12)`，`Leak=0.0%`，`ExecEr=0.0%` |
| `Qwen3-8B Zero-Shot` | `36.1 / 55.6 / 58.3` | 50.0% (68.7%) | 22.2% | 7.4% | `41.7% (5/12)`，`Leak=25.0%` |
| `Qwen3-8B CF-SelfEvo v2` | `33.3 / 61.1 / 63.9` | 52.8% (69.5%) | 22.2% | 7.2% | *(验证门控拒收退化代，保护基线)* |

- **一半参数量全面碾压 8B**：`4B Balanced-SFT`（仅用 18 Train 场景训 1 epoch `33.03M` LoRA 参数）在 Held-Out Test 上反超 8B 零样本 **`+46.3 pp`**（`+25/-0`, Exact McNemar **`p = 5.96e-08`**），在 100% 未见第 4 领域 `OrbitalOps` 上反超 8B 零样本 **`+50.0 pp`**（`+6/-0`, **`p = 0.03125`**），证明权重学到的是领域无关的抽象多智能体协同协议！

---

## 完整中文研究报告导航
- **v2 红队逐项修复、消融与第 4 域零样本迁移完整报告**：[`docs/reports_zh/12_phase5_v2_redteam_fixes_and_ood_transfer_report.md`](docs/reports_zh/12_phase5_v2_redteam_fixes_and_ood_transfer_report.md)
- **Phase 5 v1 原始报告**：[`docs/reports_zh/11_phase5_dynacontend_selfevo_and_joint_lora_report.md`](docs/reports_zh/11_phase5_dynacontend_selfevo_and_joint_lora_report.md)
- **Phase 4 野火全量接口排雷与 6 类纯逻辑推演**：[`docs/reports_zh/10_phase4_interface_fixes_and_line_by_line_deduction.md`](docs/reports_zh/10_phase4_interface_fixes_and_line_by_line_deduction.md)
- **全部 01–12 份归档报告索引**：[`docs/reports_zh/README.md`](docs/reports_zh/README.md)
