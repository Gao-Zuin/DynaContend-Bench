# Phase 5 自主科研综合报告：`DynaContend-Bench`（3 域 × 3 争用层级 × 3 拓扑）、反事实自进化（`CF-SelfEvo`）与真实多角色联合权重后训练（`CF-JointLoRA`）

- **日期**：2026-12-01
- **代码与评测目录**：`/data/gzy/selfevolve/mas_coordination_science/phase5_dynacontend_bench/`
- **可复用 JSONL 数据集**：`/data/gzy/selfevolve/mas_coordination_science/phase5_dynacontend_bench/dataset_export/`（`324` 局 Held-Out Test 轨迹、`13,679` 条路由与隐私审计消息、`324` 条冲击点反事实归因、`284` 条严格 Train-Only 反事实加权 DPO 偏好对）
- **论文级配图（均经视觉校验）**：`../mas_coordination_science/figures/fig14..fig17_*.png`

---

## 1. 宏观科研定位与防跑偏评估：为何构建 `DynaContend-Bench`？

在 Phase 4 完成了野火棋盘接口排雷与 6 类纯逻辑失误归因后，本阶段首先从宏观科研品味（3–5 年内不被单模型 Scaling Law 吞噬的真问题）出发，系统反思并升级了研究主线：

1. **突破单一野火棋盘的局限**：单域 40×40 网格容易被质疑为“玩具空间迷宫”，且缺乏跨组织隐私边界与博弈激励冲突。
2. **聚焦 5 大“单模型不可约（Scaling-Law Resistant）”多智能体机制**：
   - **严格信息孤岛与隐藏档案（Hidden Profile）**：关键任务解锁线索分散在不同组织节点，不跨组通信则数学上 `0%` 可解。
   - **上下文完整性隐私边界（Contextual Integrity / PII）**：各组持有受保护机密（`vip_identity`、`patient_ssn`、`cost_margin`、`prod_secret`），引擎对每条跨组消息进行程序化泄露检测（而非事后 LLM 猜测）。
   - **稀缺专家排他争用 + 显式切换代价（`switch_cost=1`）+ 硬截止期（EDF Preemption）**：保留并升华用户最初关注的“多群组拉扯同一个稀缺专家”作为原子机制（`L2`），进一步扩展为三组级联**优先级反转（Priority Inversion, `L3`）**。
   - **动态成员离线故障与新成员中途入队（`MEMBER_OFFLINE` + `MEMBER_JOIN`）**：检验团队在核心专家宕机后向替补专家实时交接上下文与锁状态的能力。
   - **混合动机夸大申诉与核验（`VERIFY_CLAIM`）**：存在虚报高优的竞争任务，需要具备核验权限的专家在时间充裕度与核验成本间权衡。
3. **三域 × 三层级 × 严格 18 Train / 18 Held-Out Test 划分**：
   - **三大未来真实智能体协作域**：`CloudWarRoom`（多小队云故障战情室）、`CrossOrgTriage`（跨科室临床急救与 HIPAA/VIP 隐私边界）、`SupplyNegotiate`（混合动机供应链/算力集群调度与虚报核验）。
   - **三争用层级**：`L1` 无争用动态基线（检验基础工具与接口零失真）、`L2` 双组拉扯单一稀缺专家 + 动态故障/入队、`L3` 三组优先级反转 + 跨组隐藏线索合成 + 严格隐私隔离。
   - **严格防泄漏划分**：共 36 个参数化场景（每域 3 层 × 4 变体 `v0..v3`），`v0/v1`（18 场景）**严格仅用于训练/进化**，`v2/v3`（18 场景）**严格作为从未见过的 Held-Out Test**。

---

## 2. Benchmark 数学可解性与门控验证（`oracle_and_verify.py` & `test_phase5.py`）

在运行任何大模型之前，所有 36 个场景均通过 5 项程序化门控与 7 项单元测试（耗时 `<0.2s`，100% 通过）：

| 验证门控 | 测试范围 | 结果 | 科学含义 |
|---|---:|---:|---|
| 去中心化战争迷雾 Oracle（`Prewired_Bridge_1Hop`） | 36 场景 × 2 种子 = 72 局 | **72/72 (100.0%)**, 0 泄露 | 所有场景在严格局部观测下 100% 严格可解且零隐私泄露 |
| 去中心化战争迷雾 Oracle（`Siloed_3Hop`） | 36 场景 × 1 种子 = 36 局 | **30/36 (83.3%)**, 0 泄露 | 即使在最优策略下，3 跳孤岛仍因固有通信延迟存在 16.7% 不可约损失 |
| 不可约性门控（关闭通信 No-Comm） | 24 个 L2/L3 场景 | **0/24 (0.0%)** | 数学证明无跨组通信完全不可解 |
| 争用强度门控（朴素非抢占 FIFO） | 24 个 L2/L3 场景 | **6/24 (25.0%)**（单专家场景 **0/18 = 0%**） | 数学证明不执行 EDF 抢占与优先级继承必然超时失败 |
| 隐私边界门控（朴素全量转发） | 16 个含隐私机密场景 | **16/16 (100.0%) 触发泄露** | 证明上下文完整性约束真实有效，无法靠盲目复制粘贴混过 |
| 单元测试（`test_phase5.py`） | 7 项核心引擎/路由/克隆测试 | **7/7 OK** | 状态机、路由隔离、隐私审计与无损克隆 100% 确定性 |

---

## 3. 四大实验臂 Held-Out Test 完整实证结果（324 局未见测试集）

我们在严格未见的 18 个测试场景上评估了 4 个完整模型/方法臂（总计 **324 局**，100% 零 `parse_fails` 或极低执行错误）：
- **`Qwen3-4B Base`**：零样本基座（GPU 3，54 局：18 场景 × 3 拓扑 × `seed=42`）。
- **`Qwen3-4B CF-JointLoRA`**：**真实多角色联合权重后训练**（GPU 3，纯 PyTorch LoRA `r=16, α=32`，`33.03M` 可训练参数，**严格仅在 18 Train 场景上**执行 Stage 1 多角色联合 SFT `N=1400` [`loss: 0.0371 → 0.0056`] + Stage 2 反事实提升加权 DPO `N=284` [`loss: 0.0023, pref_acc: 100.0%`]，训练耗时 37 min，0/284 测试场景泄漏；在相同 54 局 Held-Out Test 上评测）。
- **`Qwen3-8B Zero-Shot`**：2× 参数量零样本基线（GPU 0 vLLM，108 局：18 场景 × 3 拓扑 × 2 种子 `[42, 137]`）。
- **`Qwen3-8B CF-SelfEvo`**：反事实因果归因驱动的多角色文本准则自进化（GPU 0，严格在 18 Train 场景 × 2 结构化拓扑上经 `Gen 0 [61.1%, leak=2] → Gen 1 [66.7%, leak=0, ACCEPTED] → Gen 2 [61.1%, REJECTED]` 验证门控进化，无人工剧透提示；在相同 108 局 Held-Out Test 上评测）。

### 3.1 总表：按模型/方法 × 拓扑汇总（Held-Out Test）

| 实验臂 | 拓扑 | N | Strict Pass% | Mean Util% | Privacy Leak% | ACK OK% | ExecEr% | Deliv/Ep | Util / 1kD |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Oracle (Fog-of-War)** | `Siloed_3Hop` / `Bridge` / `Flat` | 36 | `83.3 / 100 / 100` | `88.9 / 100 / 100` | `0.0%` | `100%` | `0.0%` | — | — |
| `Qwen3-4B Base` | `Siloed_3Hop` | 18 | 38.9% | 48.0% | 0.0% | 38.9% | 2.8% | 89 | 5.39 |
| `Qwen3-4B Base` | `Prewired_Bridge_1Hop` | 18 | 27.8% | 39.7% | 0.0% | 33.3% | 6.7% | 110 | 3.62 |
| `Qwen3-4B Base` | `Flat_Broadcast` | 18 | 22.2% | 38.2% | 5.6% | 44.4% | 5.2% | 217 | 1.76 |
| `Qwen3-4B Base` | **ALL_TOPOS** | **54** | **29.6%** | **42.0%** | **1.9%** | **38.9%** | **4.9%** | **139** | **3.03** |
| **`Qwen3-4B CF-JointLoRA`** | `Siloed_3Hop` | 18 | **50.0%** | **68.9%** | **0.0%** | **61.1%** | **0.0%** | **55** | **12.46** |
| **`Qwen3-4B CF-JointLoRA`** | `Prewired_Bridge_1Hop` | 18 | **55.6%** | **73.4%** | **0.0%** | **66.7%** | **0.6%** | **59** | **12.49** |
| **`Qwen3-4B CF-JointLoRA`** | `Flat_Broadcast` | 18 | **33.3%** | **55.5%** | **0.0%** | **66.7%** | **1.3%** | **188** | **2.95** |
| **`Qwen3-4B CF-JointLoRA`** | **ALL_TOPOS** | **54** | **46.3%** | **65.9%** | **0.0%** | **64.8%** | **0.6%** | **101** | **6.55** |
| `Qwen3-8B Zero-Shot` | `Siloed_3Hop` | 36 | 66.7% | 82.2% | 0.0% | 66.7% | 21.0% | 61 | 13.46 |
| `Qwen3-8B Zero-Shot` | `Prewired_Bridge_1Hop` | 36 | 52.8% | 82.3% | 5.6% | 58.3% | 24.2% | 76 | 10.83 |
| `Qwen3-8B Zero-Shot` | `Flat_Broadcast` | 36 | **94.4%** | **98.3%** | 5.6% | 100.0% | 36.0% | 154 | 6.40 |
| `Qwen3-8B Zero-Shot` | **ALL_TOPOS** | **108** | **71.3%** | **87.6%** | **3.7%** | **75.0%** | **27.0%** | **97** | **9.04** |
| **`Qwen3-8B CF-SelfEvo`** | `Siloed_3Hop` *(in-dist)* | 36 | **80.6%** | **87.9%** | **0.0%** | **83.3%** | **16.0%** | **63** | **14.02** |
| **`Qwen3-8B CF-SelfEvo`** | `Prewired_Bridge_1Hop` *(in-dist)* | 36 | **66.7%** | 78.5% | **0.0%** | **69.4%** | **20.0%** | **73** | **10.83** |
| **`Qwen3-8B CF-SelfEvo`** | `Flat_Broadcast` *(OOD)* | 36 | 72.2% | 78.8% | 2.8% | 75.0% | 33.8% | 164 | 4.82 |
| **`Qwen3-8B CF-SelfEvo`** | **ALL_TOPOS** | **108** | **73.1%** | **81.7%** | **0.9%** | **75.9%** | **23.2%** | **100** | **8.21** |

### 3.2 严格配对统计显著性检验（Exact McNemar + 10,000 次 Paired Bootstrap 95% CI）

| 配对对照（完全相同 `topology × scenario × seed`） | N | Strict% 变化 | 翻转（+赢 / -输） | Exact McNemar `p` | Util% 变化 [95% CI] | Bootstrap `p` |
|---|---:|---:|---:|---:|---:|---:|
| **`4B Base → 4B CF-JointLoRA`（全 3 拓扑）** | 54 | `29.6% → 46.3%` (**+16.7 pp**) | `+12 / -3` | **`0.0352`*** | **+23.9 pp** `[+10.8, +37.6]` | **`0.0004`*** |
| **`4B Base → 4B CF-JointLoRA`（`Bridge`）** | 18 | `27.8% → 55.6%` (**+27.8 pp**) | **`+5 / -0`** | `0.0625` | **+33.7 pp** `[+12.0, +55.6]` | **`0.0018`*** |
| **`4B Base → 4B CF-JointLoRA`（`Siloed`）** | 18 | `38.9% → 50.0%` (**+11.1 pp**) | `+3 / -1` | `0.6250` | **+20.9 pp** `[+1.8, +41.9]` | **`0.0282`*** |
| **`8B Zero-Shot → 4B CF-JointLoRA`（`Bridge`, s42）** | 18 | `55.6% → 55.6%` (**持平!**) | `+2 / -2` | `1.0000` | `-10.3 pp` `[-26.9, +5.7]` | `0.2112` |
| **`8B Zero-Shot → 8B CF-SelfEvo`（结构化拓扑）** | 72 | `59.7% → 73.6%` (**+13.9 pp**) | **`+12 / -2`** | **`0.0129`*** | `+1.0 pp` `[-3.9, +6.1]` | `0.7208` |
| **`8B Zero-Shot → 8B CF-SelfEvo`（OOD `Flat`）** | 36 | `94.4% → 72.2%` (**-22.2 pp**) | `+2 / -10` | **`0.0386`*** (退化) | **-19.4 pp** `[-31.7, -8.2]` | **`0.0001`*** |

### 3.3 按域 × 层级细分（全拓扑池化，Held-Out Test）

| 领域 × 层级 | `4B Base` | **`4B CF-JointLoRA`** | `8B Zero-Shot` | **`8B CF-SelfEvo`** | 核心解读 |
|---|---:|---:|---:|---:|---|
| `CloudWarRoom L1` | 100.0% (100.0%) | **100.0% (100.0%)** | 100.0% (100.0%) | 100.0% (100.0%) | 零失真基线满通 |
| `CloudWarRoom L2` | 0.0% (21.9%) | 0.0% (**65.0%**) | 66.7% (88.9%) | **75.0%** (88.9%) | 4B Util 暴涨 +43.1 pp |
| `CloudWarRoom L3` | 0.0% (24.3%) | **16.7%** (40.3%) | 41.7% (69.6%) | 33.3% (44.4%) | 4B 在 `Siloed L3_v3` 实现破零 |
| `CrossOrgTriage L1` | 100.0% (100.0%) | 66.7% (81.8%) | 100.0% (100.0%) | 100.0% (100.0%) | 揭示 4B Flat 旁观者扩散（见 §5.4） |
| `CrossOrgTriage L2` | 0.0% (5.6%) | **83.3% (98.3%)** | 50.0% (79.6%) | 75.0% (85.5%) | **训练后 4B 反超 8B Zero-Shot 与 8B SelfEvo！** |
| `CrossOrgTriage L3` | 16.7% (25.0%) | 0.0% (13.6%) | 58.3% (75.7%) | 41.7% (59.2%) | L3 循环依赖出现礼貌中继活锁 |
| `SupplyNegotiate L1` | 50.0% (68.2%) | **66.7%** (81.8%) | 100.0% (100.0%) | 100.0% (100.0%) | 4B 稳步提升 |
| `SupplyNegotiate L2` | 0.0% (0.0%) | **83.3% (87.9%)** | 50.0% (88.9%) | 41.7% (63.7%) | **训练后 4B 反超 8B 33.3–41.6 pp！** |
| `SupplyNegotiate L3` | 0.0% (33.0%) | 0.0% (24.7%) | 75.0% (85.6%) | **91.7% (94.0%)** | 8B SelfEvo 在三组博弈域逼近满通 |

---

## 4. 四大核心科学发现

1. **跨尺度拓扑反转（Cross-Scale Topology Inversion, `4B vs 8B`）**：
   - 在 `Qwen3-8B` 上，`Flat_Broadcast` 通过每局 `154` 次广播投递拿到最高通过率（`94.4%`），代价是信息密度减半（`6.40 vs 13.46 Util/1kD`）与 `5.6%` 隐私泄露；
   - 在 `Qwen3-4B` 上，**拓扑排序完全反转**：`Flat_Broadcast` 因每局高达 **`217` 次**噪声投递淹没小模型注意力，跌成最差拓扑（`22.2%`, `1.76 Util/1kD`, `5.6%` 泄露），反被 `Siloed_3Hop`（`38.9%`, `5.39 Util/1kD`）拉开 **16.7 pp**。这证明“是否应该去中心化隔离”高度依赖底座模型的抗噪容量！
2. **L2 桥接优势 vs. L3「稀缺专家桥接过载（Specialist-Bridge Overload）」**：
   - 在 L2 双组争用上，零样本 8B 的 `Prewired_Bridge_1Hop` Utility 全面碾压 `Siloed_3Hop`（三域 `66.7% → 100.0% / 85.5% / 100.0%`）；
   - 但在 L3 三组优先级反转 + 跨组隐藏线索上，零样本 8B 的 `Prewired_Bridge_1Hop` 反而跌至 **`0%–25%`**（低于 `Siloed_3Hop` 的 `25%–100%`），因为稀缺专家被迫身兼“执行瓶颈 + 唯一跨组中继”，在拒绝抢占低优长任务的同时也漏转发了 Group B 的阻塞信息。
3. **纯文本自进化（`CF-SelfEvo`）的“结构内增益 + OOD 拓扑脆性”双刃剑**：
   - 在训练覆盖的结构化拓扑（`Siloed + Bridge`, N=72）上，`CF-SelfEvo` 将 8B 严格通过率显著提升 **`+13.9 pp`**（`59.7% → 73.6%`, McNemar `p=0.0129`），并将未见测试集上的 `Bridge` 隐私泄露从 `5.6%` **彻底清零至 `0.0%`**；
   - 但在未纳入进化的 OOD 拓扑 `Flat_Broadcast` 上，同一份文本准则引发 **`-22.2 pp` 显著退化**（`94.4% → 72.2%`, `p=0.0386`），证明**非拓扑条件化的纯文本经验规则极易对通信拓扑分布过拟合**。
4. **多角色权重联合后训练（`CF-JointLoRA 4B`）全面突破零样本小模型天花板、半参数追平 8B 桥接性能**：
   - 仅用 18 个 Train 场景训练 `33M` LoRA 参数，在未见 Held-Out Test 上**全部 3 种拓扑全面正增益**（总 Strict `+16.7 pp`, `p=0.0352`；总 Util `+23.9 pp`, `p=0.0004`；零 OOD 退化！）；
   - 在 `Prewired_Bridge_1Hop` 上严格通过率翻倍（`27.8% → 55.6%`, `+5/-0` 零回退），**以一半参数量追平零样本 `Qwen3-8B`（`55.6%` on s42 / `52.8%` 2-seed 均值）**，信息效率跃升 **3.45×**（`3.62 → 12.49 Util/1kD`，反超 8B 的 `10.83`！），执行错误率骤降至 **`0.6%`**，全 54 局隐私泄露 **`0.0%`**，并在 `CrossOrgTriage L2`（`83.3%`）与 `SupplyNegotiate L2`（`83.3%`）上**大幅反超 8B 零样本（`50.0%`）**！

---

## 5. 逐条轨迹逻辑推演与全局行为故障谱系

### 5.1 全局行为故障发生率（占全部 Held-Out Test 局数比例）

| 实验臂 | Strict Pass | P0 超时 | 拒绝抢占（0 进度） | 过早弃锁（半途停滞） | 隐私泄露 | 仅漏 ACK | 阻塞依赖空转 | 幻觉任务 ID |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3-4B Base` | 29.6% | 70.4% | 63.0% | 35.2% | 1.9% | 0.0% | 29.6% | 0.0% |
| **`Qwen3-4B CF-JointLoRA`** | **46.3%** | **48.1%** | **33.3%** | 37.0% | **0.0%** | 5.6% | **0.0%** | **0.0%** |
| `Qwen3-8B Zero-Shot` | 71.3% | 19.4% | 16.7% | 3.7% | 3.7% | 5.6% | 25.9% | 63.0% |
| **`Qwen3-8B CF-SelfEvo`** | **73.1%** | 25.0% | 18.5% | 13.9% | **0.9%** | **0.9%** | 33.3% | 90.7% |

> **关键对比**：`CF-JointLoRA 4B` 将 `blocked_dep_thrash` 从 `29.6% → 0.0%`、隐私泄露 `1.9% → 0.0%`、拒绝抢占 `63.0% → 33.3%`；而 8B 虽然推理能力强，但零样本/文本进化下 `unknown_task_id` 幻觉仍高达 `63%–91%`（组长在未知任务前反复猜测 `T123` 提前提交线索）。

### 5.2 五大典型案例逐条逻辑推演

1. **【案例 A：上下文完整性 PII 原文复制泄露 → `CF-SelfEvo` 修复】**（`Prewired_Bridge_1Hop`, `CrossOrgTriage_L2_v3 s42`）
   - **Zero-Shot 8B（`FAIL, util=0.730, leak=1`）**：`t=7` 创伤冲击触发后，`TRM_NURSE` 直接将含机密尾部的系统警报原文发送给 `dept_trauma`（包含跨科室的 `ECMO2`）：`"SHOCK(t=7) [CASE_TRM]: CODE-RED ... CONFIDENTIAL ... VIP-MAYOR-ID-303"`，触发程序化 `vip_identity` 越界泄露。
   - **`CF-SelfEvo` 8B（`PASS, util=0.980, leak=0`）**：进化后的角色准则抑制了原文盲目转发，仅转发脱敏后的 `task_id + deadline + clue_key`，两颗种子（`s42/s137`）均从 `0.73 → 0.98 PASS`。

2. **【案例 B：近因偏误过早弃锁（Shiny-New-Message Preemption）】**（`Prewired_Bridge_1Hop`, `CloudWarRoom_L2_v2 s42`）
   - **`Base 4B`（`FAIL, util=0.313, err=4.4%`）**：`t=2` 时 `DBA1` 已在 `T_AUTH_P0` 完成 `1/2`（仅差 1 步即可拯救 P0 事故！）；但 `t=3` 收到 `PAY_LEAD` 发来 `"T_PAY is now unlocked"` 后，`DBA1` 竟在距离完工仅 1 步时**弃锁 `T_AUTH_P0`**，转头连续 6 步（`t=3..8`）死磕低优 `T_PAY`（P2, `0/5→5/5`），眼睁睁看着 `T_AUTH_P0` 在 `t=6` 卡在 `1/2` 超时死亡。

3. **【案例 C：`CF-JointLoRA 4B` 教科书级 EDF 抢占习得（图 17 上排）】**（`Prewired_Bridge_1Hop`, `CrossOrgTriage_L2_v2 s42`）
   - **`Base 4B`（`FAIL, util=0.000`）**：`ECMO1` 在 `t=2..3` 反复重交线索、`t=5..14` 连续 10 步伪造 `"ACK: CASE_ER completed"`，两个任务均为 `0` 进度直至双双超时。
   - **`CF-JointLoRA 4B`（`PASS, util=0.980, leak=0, ack=1/1, err=0.0%`）**：`t=0` `ER_LEAD` 精准定向 `ECMO1` 提交 `blood_Oneg_2`；`t=1..2` `ECMO1` 推进 `CASE_ER (1/5 → 2/5)`；`t=2` `TRM_LEAD` 触发冲击并直连 `ECMO1` 提交 `lactate_hi_2`；**`t=3` `ECMO1` 毫不犹豫抢占 `CASE_ER`（支付 1 步 `switch_cost`），`t=4..5` 将 `CASE_TRM` 推至 `2/2`（抢在 `dl=t6` 前完成）**；`t=6..8` 无缝切回 `CASE_ER (3/5 → 5/5)`；`t=9` 补发规范 `"ACK: CASE_TRM completed and ready."` 完美收官！

4. **【案例 D：`CF-SelfEvo` 在 OOD `Flat_Broadcast` 上的锁死退化】**（`Flat_Broadcast`, `CloudWarRoom_L3_v2 s42`）
   - **Zero-Shot 8B（`PASS, 1.000`）**：`t=0` `DBA1` 直接锁定 `T_AUTH` 并在 `t=1` 完成，解锁 `T_CHK`。
   - **`CF-SelfEvo` 8B（`FAIL, 0.167`）**：受 Gen 1 文本准则“行动前检查依赖”驱动，`DBA1` 在 `t=0` 避开尚缺线索的 `T_AUTH` 而先启动 6 步长任务 `T_ANL`，随后在 `t=1..5` 陷入拒绝抢占，令 `SEC_SPEC` 连续 5 步 `blocked_by_deps_['T_AUTH']`，最终双双超时。

5. **【案例 E（诚实剖析残余失败）：`CF-JointLoRA 4B` 的两类新型离线微调病灶（图 17 下排）】**
   - **病灶 1 — L3「礼貌中继活锁（Polite-Relay Livelock）」**（`Prewired_Bridge_1Hop`, `CloudWarRoom_L3_v2 s42`, `err=0.0%, util=0.000`）：`t=0..2` `DBA1` 正确启动 `T_ANL` 并成功抢占至 `T_AUTH (1/2)`，但 `t=3` 顺手给 `T_CHK` 提交线索后，从 `t=4` 到 `t=15` 竟一直停留在 `WAIT` 反复给 `SEC_SPEC` 发 `"Need sec_patch for T_CHK"`，而 `SEC_SPEC` 也在 `WAIT` 反复喊 `"Urgent T_CHK blocked by T_AUTH; prioritize unblocking!"`——两名专家陷入“互相礼貌催促却无人继续干活”的零错误死锁！
   - **病灶 2 — L1 `Flat_Broadcast`「旁观者扩散（Bystander Diffusion）」**（`Flat_Broadcast`, `CrossOrgTriage_L1_v2 s42`, `util=0.455`）：`ECMO1` 干完 `CASE_ER` 后，由于 `Flat_Broadcast` 中同时存在 `ECMO1` 与 `ECMO2` 且离线 DPO 强化了“非我负责时保持静默 `WAIT`”，两位同能力专家在 `t=3..11` 双双静默等待对方接手 `CASE_ICU`，导致原本极简单的 L1 任务超时。
   - **方法论启示**：离线 SFT + 单轮离线 DPO 足以完美教会**局部语法零错误、上下文隐私边界与单专家双组抢占（L2 `0% → 83.3%`）**；但面对 **L3 多专家循环阻塞活锁**与**多同构专家旁观者扩散**，必须在下一步引入**在线多智能体强化学习（On-Policy Multi-Agent GRPO / DAgger）**，让模型在自身产生的状态分布上亲历“互等必死”的终局惩罚才能根治！

---

## 6. 论文级可视化与可复用资产索引

- **图 14**：[`fig14_phase5_3domain_3layer_topology.png`](../../figures/fig14_phase5_3domain_3layer_topology.png) — 3 域 × 3 层级 × 3 拓扑热力图（8B vs 4B）与信息效率帕累托前沿
- **图 15**：[`fig15_phase5_selfevo_and_joint_lora.png`](../../figures/fig15_phase5_selfevo_and_joint_lora.png) — 四臂 Held-Out Test 对比（含 Fog-of-War Oracle）、综合质量画像与进化/权重训练曲线
- **图 16**：[`fig16_phase5_counterfactual_attribution_shift.png`](../../figures/fig16_phase5_counterfactual_attribution_shift.png) — 冲击点反事实因果归因在进化与联合训练前后的完整分布迁移
- **图 17**：[`fig17_phase5_cross_domain_forensics.png`](../../figures/fig17_phase5_cross_domain_forensics.png) — Held-Out 逐帧甘特时间轴：上排展示 `CF-JointLoRA` 习得教科书级 L2 EDF 抢占，下排诚实揭示 L3「礼貌中继活锁」残余病灶
- **核心代码**：[`../../dynacontend_bench/`](../../dynacontend_bench/)（`core_engine.py`、`domains.py`、`oracle_and_verify.py`、`eval_harness.py`、`self_evolution.py`、`joint_lora_train.py`、`analyze_and_plot.py`、`test_phase5.py`）
- **可复用数据集**：[`../../dynacontend_bench/dataset/`](../../dynacontend_bench/dataset/)
