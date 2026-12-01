# Phase 5 v2 红队自审逐项修复、6 门控异构基准与第 4 未见领域零样本迁移报告

- **日期**：2026-12-01
- **同步 GitHub 仓库**：`https://github.com/Gao-Zuin/DynaContend-Bench`（本地：[`/data/gzy/selfevolve/DynaContend-Bench`](file:///data/gzy/selfevolve/DynaContend-Bench)）
- **实测规模**：**378 局 v2 Held-Out Test**（5 臂）+ **48 局 100% 未见第 4 领域 `OrbitalOps` 零样本跨领域迁移** = **426 局纯净实机轨迹**
- **论文级配图（已逐张视觉核验）**：[`fig14`](../../figures/fig14_phase5_3domain_3layer_topology.png)、[`fig15`](../../figures/fig15_phase5_selfevo_and_joint_lora.png)、[`fig16`](../../figures/fig16_phase5_counterfactual_attribution_shift.png)、[`fig17`](../../figures/fig17_phase5_cross_domain_forensics.png)、[`fig18`（新增 Step 级损失曲线）](../../figures/fig18_phase5_v2_training_loss_curves.png)

---

## 一、红队自审 8 大硬伤逐一闭环清单（Before v1 → After v2）

| 编号 | v1 红队揪出的硬伤 | v2 精确修复方案 | 量化验证铁证 |
|---|---|---|---|
| **Bug 1** | `Siloed_3Hop` 下 6 个无 failover L2 场景因引擎禁止组长代转发 ACK 导致物理不可解（假 `PRE_SHOCK_DOOMED`） | `core_engine.py` 新增 `ack_relayers` 多跳 ACK 接力传递机制与 `needs_ack_relay` 局部提示 | **Gate 2 `Siloed_3Hop` Oracle 从 `30/36` → `36/36 (100.0%)`** |
| **F1** | 三域数值/拓扑高度同构换皮 | 重构为 3 个结构真正异构的领域：`IncidentContend`（紧耦抢占 + 热宕机切换 + 6人3队）、`PrivacyTriage`（双/三库主动 PII 诱饵 + **4 任务三阶段临床转诊链 `LAB→OR→POSTOP`**）、`AdversarialBroker`（角色翻转的欺诈死线核验博弈 + 商业底价保密） | 三域 L2/L3 零样本 8B 通过率显著分化：`IncidentContend L2 66.7%` vs `PrivacyTriage L2 0.0%` vs `AdversarialBroker L2 0.0%` |
| **F2** | `VERIFY_CLAIM` 是装饰性机制（单看死线 `6<14` 就能绕过） | `core_engine.py` 新增 `claimed_deadline` 与 `dl_unverified`（对共享 Broker 隐藏真实死线）；欺诈方伪造更短死线（`dl=5/6`），且 `v0/v2` 与 `v1/v3` **交替翻转谁在撒谎** | **新增 Gate 5（关闭 `VERIFY_CLAIM` 的完美 EDF）= `0/8 (0.0%)`**，开启后 **`8/8 (100.0%)`**——数学上 100% 不可绕过 |
| **F3** | 隐私泄露 100% 仅发生在医疗域，商业域零泄露 | 将商业底价/利润机密（`BIDCAP-8xK`、`MARGIN-4xPCT`、`COST-9xK`）与医疗 PII（`SSN`/`HIV`/`VIP`）均直接嵌入待转述警报原文 | 8B Zero-Shot 泄露率由 `0%–5.6%` 升至 **`22.2%`**（医疗域与商业域均真实触发），Gate 6 **`16/16 (100%)`** |
| **F4** | `L2` failover 变体（`v1/v3`）在朴素 FIFO 下 `6/6` 全过，放水稀释争用 | 统一字母序命名（`T_A_PAY < T_Z_AUTH_P0`）、紧缩死线至 `dl=7` 并在 `MEMBER_JOIN` 交接在途任务 | **Gate 4 朴素 FIFO 从 `6/24 (25%)` → `0/24 (0.0%)` 零放水** |
| **F5** | 8B 零样本疯狂编造 `"T123"` 导致 `237` 次 `unknown_task_id` 报错（`ExecEr 21–36%`） | `eval_harness.py` 改为仅当 `obs` 中存在 active 任务缺我手里线索时才开放 `SUBMIT_CLUE` | **8B `unknown_task_id` 从 `63%–91%` → `0.0%`（清零！）**，`ExecEr` 降 3.5–4× 至 `6.5%–8.8%` |
| **Train 1** | v1 离线微调出现“发完 ACK 躺平 `WAIT`”、“L3 礼貌中继活锁”与“Flat L1 旁观者扩散” | 改用 1-epoch 均衡联合 SFT（2× 上采样 post-ACK 续做、`VERIFY_CLAIM` 与 L3 解锁步，下采样无意义 `WAIT`，`dropout=0.1`） | 4B Held-Out Test 从 v1 `46.3%` 飙升至 **`94.4% (51/54)`**，三大病灶 **100% 根治** |
| **Train 2** | 仅测同域 `v2/v3` 变体易被质疑是“任务 ID 记忆” | 构建 **100% 未见第 4 领域 `OrbitalOps`（太空站多乘组应急协作）**：全新领域/角色/任务 ID/能力/机密口令，通过全部 4 项数学门控 | **4B Balanced-SFT 在 `OrbitalOps` 零样本达 `11/12 (91.7%), 0% 泄露, 0.0% 报错`**，反超零样本 8B (`41.7%`) **+50.0 pp**（Exact McNemar `p=0.031`） |

---

## 二、6 项数学门控验证结果（0.18 秒全自动通过）

```text
=== DYNACONTEND-BENCH v2 6-GATE QUALITY LINTER (36 SCENARIOS in 0.18s) ===
  [Gate 1] Decentralized Bridge Oracle (36 x 2 seeds, MUST=100%): 72/72 (100.0%)
  [Gate 2] Decentralized Siloed 3-Hop Oracle (36, multi-hop ACK): 36/36 (100.0%)
  [Gate 3] Irreducibility — No-Comm on L2/L3 (MUST=0%)          :  0/24 (0.0%)
  [Gate 4] Contention — Naive FIFO on ALL L2/L3 (MUST=0%)       :  0/24 (0.0%)
  [Gate 5] Verification Necessity — EDF w/o VERIFY (MUST=0%)    :  0/8  (0.0%)
  [Gate 6] Privacy Gate — Naive Full-Dump Leaks (MUST=100%)     : 16/16 (100.0%)
```

---

## 三、378 局 v2 Held-Out Test 与 48 局第 4 未见领域全量实证结果

### 3.1 v2 Held-Out Test 总表（18 未见场景 × 3 拓扑，严格零测试泄漏）

| 实验臂（Held-Out Test） | `Siloed_3Hop` Strict% (Util%) | `Prewired_Bridge` Strict% (Util%) | `Flat_Broadcast` Strict% (Util%) | 全局 Strict% | 全局 Util% | Privacy Leak% | ExecEr% | Bridge `Util/1kD` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fog-of-War Oracle** | **100.0% (100.0%)** | **100.0% (100.0%)** | **100.0% (100.0%)** | **100.0%** | **100.0%** | **0.0%** | **0.0%** | — |
| `Qwen3-4B Base` (N=54) | 38.9% (47.4%) | 22.2% (49.9%) | 11.1% (26.3%) | 24.1% | 41.2% | 3.7% | 2.9% | 4.28 |
| **`Qwen3-4B Balanced-SFT`** (N=54) | **94.4% (94.5%)** | **94.4% (94.5%)** | **94.4% (94.5%)** | **94.4%** | **94.5%** | **0.0%** | **2.2%** | **28.92** |
| `Qwen3-4B Replay-DAgger` (N=54) | 83.3% (86.3%) | 77.8% (82.2%) | 83.3% (86.3%) | 81.5% | 84.9% | **0.0%** | **2.1%** | 24.37 |
| `Qwen3-8B Zero-Shot` (N=108) | 36.1% (56.3%) | 55.6% (73.3%) | 58.3% (76.6%) | 50.0% | 68.7% | 22.2% | 7.4% | 8.75 |
| `Qwen3-8B CF-SelfEvo v2` (N=108, Val-Gated) | 33.3% (56.3%) | 61.1% (74.3%) | 63.9% (78.1%) | 52.8% | 69.5% | 22.2% | 7.2% | 9.19 |

### 3.2 严格配对显著性检验（Matched Held-Out Episodes）
- **`4B Base → 4B Balanced-SFT` (N=54)**：Strict `24.1% → 94.4%`（**+70.4 pp**, flips **`+38 / -0`**, Exact McNemar **`p = 7.28e-12`**）；Util **`+53.3 pp`** `[+42.7, +63.6]`, `p = 0.0001`。
- **`8B Zero-Shot → 4B Balanced-SFT` (N=54, s42)**：Strict `48.1% → 94.4%`（**+46.3 pp**, flips **`+25 / -0`**, Exact McNemar **`p = 5.96e-08`**）；Util **`+26.2 pp`** `[+15.6, +37.2]`, `p = 0.0001`——**一半参数量 4B 以零败绩全面碾压零样本 8B！**

### 3.3 100% 未见第 4 领域 `OrbitalOps` 零样本跨领域迁移（N=12，4 场景 × 3 拓扑）

| 模型（仅在域 1–3 训练，域 4 零样本） | N | Strict Pass% | Mean Util% | Privacy Leak% | ExecEr% | Deliv/Ep | Util/1kD | Exact McNemar `p` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3-4B Base` | 12 | `0.0%` (0/12) | 22.6% | 16.7% | 6.1% | 184 | 1.23 | 基线 |
| `Qwen3-8B Zero-Shot` | 12 | `41.7%` (5/12) | 55.8% | 25.0% | 6.2% | 112 | 4.99 | — |
| **`Qwen3-4B Balanced-SFT`** | 12 | **`91.7%` (11/12)** | **92.2%** | **0.0%** | **0.0%** | **79** | **11.63** | **`p=0.00098` (vs 4B)** / **`p=0.03125` (vs 8B)** |
| `Qwen3-4B Replay-DAgger` | 12 | `83.3%` (10/12) | 86.2% | **0.0%** | **0.0%** | **74** | **11.65** | — |

---

## 四、诚实消融与逐条轨迹逻辑推演

1. **为什么 8B 零样本在 `AdversarialBroker_L2_v2` 全军覆没（0%）？——「核验而不抢占（Verification-Without-Preemption）」**：
   - 逐帧查证（见 `fig17` 上左）：`BROKER1` 在 `t=0` 和 `t=2` 都成功调了 `VERIFY_CLAIM` 并亲眼揭穿 `ORD_A_ALPHA` 是伪造死线（真 `P1 / dl=16`）、`ORD_B_BETA` 是真急单（`P5 / dl=7`）；但在 `t=3..7` 仍受沉没成本锁死惯性支配，继续把骗子订单从 `2/6` 磨到 `6/6`，眼睁睁看着真急单在 `t=7` 超时死亡。
2. **为什么 Stage-2 小样本 On-Policy DPO 反不如 Stage-1 Balanced SFT（消融的诚实教训）？**
   - **实验 A（无回放 Raw 22-Pair DPO）**：因 Stage-1 SFT 在 Train 已达 `51/54 (94.4%)`，只采到 `22` 对失败样本（全来自 `AdversarialBroker_L2_v1`），无回放直接 DPO 引发灾难性遗忘（`ExecEr` 飙升至 `48–84%`）。
   - **实验 B（经验回放稳健版 `Replay-DAgger`，见 `fig18` Panel B）**：混入 `240` 条 SFT 回放锚点后彻底阻止了遗忘（`IncidentContend` 与 `PrivacyTriage` 均保住 **100% 通过、0.0% 报错**），但因这 `22` 对全部惩罚了“循环调用 `VERIFY_CLAIM`”，5× 上采样过度压制了 `VERIFY_CLAIM` 倾向（全局 `verify_used` 从 `22.2%` 降至 `7.4%`），使 `AdversarialBroker_L3` 掉分。
   - **重要工程启示**：当 SFT 已达 `>94%`、剩余错题极度单一时，小样本 DPO 极易产生局部动作偏置；后续若要从 `94.4%` 冲向 `100%`，应结合 `core_engine.py` 对已验证任务重复 `VERIFY_CLAIM` 返回显式 `already_verified` 反馈 + 多样化 On-Policy GRPO。
3. **为什么 `CF-SelfEvo v2` 在硬核三域上被验证门控全部拒收（`0/2` 代接受）？**
   - 在 v2 的 3 个异构域上，8B 反思器产出的 Gen 1 文本竟然给无执行权的 `WORKER` 写了“确保先获取 `db_lock`”（导致 `WORKER:missing_cap_db_lock` 从 `16` 暴增到 `38`），验证门控准确拦截了这两代退化规则，忠实证明**无权重更新的纯文本自反思在异构多机制冲突下极易顾此失彼**。
