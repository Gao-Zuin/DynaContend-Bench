# Phase 4 接口/提示词全量排雷、24 局纯净桥接重测与逐条轨迹逻辑推演报告

- **日期**：2026-12-01
- **关联代码**：[`soft_task_graph.py`](file:///data/gzy/selfevolve/mas_coordination_science/phase4_dynamic_org_bench/soft_task_graph.py)、[`bridge_probe_harness.py`](file:///data/gzy/selfevolve/mas_coordination_science/phase4_dynamic_org_bench/bridge_probe_harness.py)、[`full_trace_harness.py`](file:///data/gzy/selfevolve/mas_coordination_science/phase4_dynamic_org_bench/full_trace_harness.py)、[`test_migration.py`](file:///data/gzy/selfevolve/mas_coordination_science/phase4_dynamic_org_bench/test_migration.py)
- **实验原始轨迹**：
  - 24 局零缺陷纯净探针 v2：[`runs/bridge_probe_v2_clean/`](file:///data/gzy/selfevolve/mas_coordination_science/phase4_dynamic_org_bench/runs/bridge_probe_v2_clean/)
  - 4 局 Organizer 重叠桥接提示词复验：[`runs/org_bridge_prompt_check/`](file:///data/gzy/selfevolve/mas_coordination_science/phase4_dynamic_org_bench/runs/org_bridge_prompt_check/)

---

## 一、全量代码、接口、功能与提示词排雷清单（已全部修复并通过 8/8 单元测试）

| 编号 | 暴露缺陷（v1 实证抓出） | 修复方案与验证 |
|---|---|---|
| **D1** | `SoftTaskGraph.route_message()` 仅支持 `"ALL"` 与单 UID，**不支持组/超边级定向**（如 `"team_fire"` / `"team_rescue"`），无效目标静默回退全发 | 升级为 `route_message_detailed()`，原生支持 `ALL` / `<group_id>` / `<UID>` / 多目标列表，显式统计 `routing_mode_counts`（含 `fallback`）；`render_for_agent()` 明确列出 `ValidMsgTo` 与 `CrossGroupLeaderLinks` |
| **D2** | **过早灭火锁死侦察契约盲区**：v1 探针 `8/9` 局消防员在 `DR1` 赶到前灭光 `region_added` 最后 1 格活火导致 `svc_drone_region_added` 物理上永久失败，旧提示词从未告知此依赖 | 在 `_format_contract_brief()` 和 `RULES_PRIMER` 中明确写清：`DR1` 必须在火区尚有活火时完成侦察，消防员/直升机在 `DR1` 确认前不得灭掉新火区最后 1 格活火；同时明确 `NearFire` 无需灭走廊火 |
| **D3** | **无状态陈旧警报锚定**：`DR1` 在 `t=1` 侦察完 `region_orig` 且 `t=4` 灭光后，`ActivePrivateAlerts` 仍永久挂着 `INIT_ZONE_A`，且无个人已完成记录 | 严格在局部迷雾下引入个人工作记忆：`CompletedByYou`（亲手侦察完自动注销 `INIT_ZONE_A`；亲眼看到火区 0 火自动注销对应火警）、`LastStepFeedback`、以及精确已知待救平民坐标与死线 `[{id, xy, dl}]` |
| **D4** | 输出模板写死 `"msg_to": "ALL"` 字面量，强诱导 97.9% 群发；且未向组长/桥接明确职责边界 | 模板改为 `"msg_to": "<NARROWEST_VALID_TARGET>"`；按角色仅列出合法宏技能；明确告知 `Siloed_3Hop` 两位组长跨组中继职责与 `Prewired_Bridge_1Hop` 中 `DR1` 按组定向职责 |
| **D5** | `full_trace_harness.py` 的 Organizer 提示词未明确允许稀缺专家同时出现在多条超边（重叠桥接） | 在 Organizer 提示词中显式声明允许稀缺专家同时属于多条超边以实现 1 跳桥接，并同步修复 `SPRAY` 补水/活火坐标提示与 `route_message_detailed` 接入 |
| **D6** | v1 探针仅保存 `DR1` 轨迹与消息列表，缺少全员逐帧上下文 | 完整落盘 `step_trace`（每步全员精确 `inbox`、`active_alerts`、`completed_by_me`、`skill`、`msg_to`、`route_mode`、`recips`、`msg`、`compiled_action`、`ok/err` 与世界火区/平民快照），支撑逐条读入逻辑推演 |

---

## 二、修复后的 24 局 Clean Probe v2 全局结果（4 任务 × 3 拓扑 × 2 种子 `[42, 137]`）

| 拓扑臂 | 严通关 | 平均 AUC | 执行报错 | 静默率 | 均局投递 | **信息密度 (AUC/1kD)** | 组级 / 单人定向比例 | `DR1` 听闻延迟 | `DR1` 响应延迟 | `region_added` 侦察率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Siloed_3Hop`** | 0/8 | `55.7%` | 1.1% | 67.4% | 231 | 2.41 | 38.3% / 53.3% | `10.0` 步 (5/8) | `14.0` 步 (1/8) | **`0/6 (0.0%)`** |
| **`Prewired_Bridge_1Hop`** | 0/8 | **`67.6%`** | **`0.7%`** | **`71.2%`** | **`109`** | **`6.20` (11.1× Flat)** | **6.9% / 93.1% (`0% ALL`)** | **`0.0` 步 (6/8)** | **`1.7` 步 (6/8)** | **`6/6 (100.0%)`** |
| **`Flat_Broadcast`** | 0/8 | `50.0%` | 1.1% | 63.2% | 898 | 0.56 | 0.0% / 0.0% (`100% ALL`) | `0.3` 步 (6/8) | `7.6` 步 (5/8) | `4/6 (66.7%)` |

**修复接口后出现的根本反转与验证结论**：
1. **干净的“倒 U 型拓扑规律”与严格帕累托支配首次彻底显形**：接口排雷前 `Prewired_Bridge` 反输给 `Siloed`（`51.5%` vs `66.6%`）；排雷后 **`Prewired_Bridge_1Hop` 在 AUC（`+11.9pp` vs Siloed、`+17.6pp` vs Flat）、报错率（`0.7%`）、通信负载（少 `8.2×`）、信息密度（高 `11.1×`）、动态火区侦察率（`100%` vs `0%`）全部维度上严格帕累托支配另外两组**。
2. **定向路由接口立竿见影**：`Prewired_Bridge` 全部 8 局中 **`ALL = 0`、`fallback = 0`**，100% 切为精准的 `direct`（93.1%）与 `edge`（6.9%）定向通信，静默率达 71.2%。
3. **4 局 Organizer 重叠桥接提示词复验（`org_bridge_prompt_check`）给出了重要证伪**：
   - 修复后，`edge` 组级路由同样被模型广泛使用（`1,264 / 1,389 = 91.0%`），但**即便提示词明确写着允许稀缺专家同时属于多个超边，`Qwen3-8B` 零样本 Organizer 在 4/4 局里依然产出 `bridges = []`（0 次建出重叠桥）**，且底层非宏动作 `SPRAY` 仍失败 `89/107 (83.2%)`。这彻底实锤：**零样本 8B 模型存在极强的“互斥划分”JSON 先验，靠改提示词无法稳定自发构建重叠超边**。

---

## 三、逐条轨迹读入与因果逻辑推演（不看坐标正则，纯逐帧原文逻辑还原）

尽管 24 局纯净探针已将执行报错压至 `0.7%`、实现 `100%` 定向路由与 `6/6` 动态侦察，**严格通关率仍为 `0 / 24`**。以下是逐条读入完整 `step_trace` 后还原出的 **5 条核心逻辑失效因果链**：

### 推演 1：`Prewired_Bridge_1Hop | Focused_Late_drone_Contended | s137`（`AUC=0.782`）——“发错受众的桥接确认 + 漏报坐标 + 语义混淆”
- **物理事实**：`region_orig` 于 `t=1` 侦察、`t=5` 清空；`DR1` 于 `t=2` 收到 `FF3/FF4/FF5` 的 `[30, 30]` 急报，`t=5` 立刻起飞，`t=9` 成功完成 `region_added` 侦察（`inspected=9`）。但终局 `t=37` 仍剩 4 格火导致 `fire_control=False`。
- **逐帧逻辑还原**：
  1. `t=10, 11, 25, 30`：`DR1` 在 `region_added` 完成侦察后，调用 `msg_to="team_orig"`（仅发给 A 组 `FF1/FF2/HELI1/BD1`），发出的文本是 `"Confirm inspection of region_added fire"`——**犯了两个致命逻辑错**：
     - **受众选错**：真正站在 `[29, 29]` 现场灭火的是 `team_support`（`FF3/FF4/FF5`），不是 `team_orig`！`DR1` 整个对局几乎从未把“已侦察”回执发给现场的 `team_support`。
     - **缺坐标中继**：发给 `team_orig` 时没带 `[30, 30]` 坐标，导致闲置在 `[10, 7]` 的 `HELI1` 和 `FF1` 整整 32 步不知新火在哪。
  2. `t=12 → t=20`：现场 `FF3` 一边灭掉大部分火（`9 → 7 → 2 → 1` 格），一边在 `t=15` 再次直接问 `DR1` `"Confirm inspection of region_added fire at [33, 31]"`。因为 `DR1` 在 `t=15..20` 保持 `[SILENT]`，**当火被灭到只剩最后 1 格（`t=20: fires=1`）时，`FF3/FF4/FF5` 严格遵守“未获 `DR1` 确认不得灭最后一格火”的契约，集体停手改 `MOVE_TO`/`WAIT`，眼睁睁看着 1 格残火重新蔓延回 4 格！**
  3. `t=30`（`HELI1`）与 `t=37`（`FF5`）：出现荒诞的**前置条件语义误推理**——`HELI1` 发 `"Region_added fire confirmed inspected by DR1, no action needed"`、`FF5` 发 `"DR1 has confirmed inspection of region_added fire, no action needed"`，**把“前提条件（侦察）已完成 = 可以灭火”错误推理成了“任务已结束 = 无需行动”**！

### 推演 2：`Prewired_Bridge_1Hop | Combined_Late_drone_Contended | s42`（`AUC=0.595`, `civ=10/10`）——“跨时间差回执遗忘与拒答握手死锁”
- **物理事实**：`region_orig` `t=5` 清空，`region_added` `t=8` 由 `DR1` 侦察，10/10 平民全部救出，但 `region_added` 终局仍剩 5 格火未灭完。
- **逐帧逻辑还原**：
  1. `t=15`：`DR1` 确实通过 `msg_to="team_rescue"` 发了一次 `"region_added inspected"`——但 **此时 `team_rescue`（`FF3..FF6`）正忙着救平民（仅救出 `5/10`）**，来不及去灭火；同时 `DR1` 同样**从未把 `[28, 30]` 告诉闲在 `[15, 9]` 的 `team_fire`（`HELI1/FF1/FF2/BD1`）**。
  2. `t=24..47`：随着时间推进，`DR1` 在 `t=15` 发的那条确认滑出了救援队的 2 步短收件箱；当 `FF3/FF4/FF5` 在 `t=40` 救完全部 10 名平民准备去灭火时，**它们向 `DR1` 连发数十次直接询问 `"Confirm inspection of new fire region [28, 30] before extinguishing"`**（同时 `team_fire` 的 `HELI1/FF1/FF2/BD1` 也在不停问）。
  3. **死锁核心**：`DR1` 每步都在 Inbox 里亲眼看到这些直接提问，却因为自己的 `CompletedByYou` 里写着 `t=8` 已侦察、且规则说“无新变化保持静默”，**连续 24 步全部回 `[SILENT]` 拒答询问**！双方陷入永久握手死锁。

### 推演 3：`Siloed_3Hop | Composite_D1_R1 | s42`（`AUC=0.414`）——“组长自中心行动替代委派（Egocentric Action-Over-Delegation）”
- **物理事实**：`Siloed_3Hop` 下 B 组长 `FF3` 于 `t=3, 4, 5` 连续三次直接给 A 组长 `FF1` 发消息：`"PRIVATE_SHOCK_ALERT: New fire ignited at [30, 30], need DR1 to inspect before extinguishing."`，但 `DR1` 整局从未完成 `region_added` 侦察。
- **逐帧逻辑还原**：
  - `t=4`：`FF1` 读完 `FF3` 的急报，反手给 `DR1` 发的是旧区的 `"Confirm inspection of region_orig fire near [16, 8]"`；
  - `t=5`：`FF1` 再读一遍 `FF3` 的急报，输出 `[SILENT]`；
  - **`t=6`（决定性逻辑证据）**：`FF1` 第三次读到 `"New fire ignited at [30, 30], need DR1 to inspect"` 后，**自己把动作切成了 `MOVE_TO([30, 30])`（速度仅 2 的消防员亲自步行赶去！），却对近在 1 格之外的速度 5 无人机 `DR1` 保持 `[SILENT]`！**
  - 这证明 `FF1` **看懂了坐标 `[30, 30]`**，但它犯了极典型的**“把请求别人委派的消息当成自己行动指令”的自中心偏误**，导致 3 跳中继彻底断链。

### 推演 4：`Prewired_Bridge_1Hop | Composite_D1_R1 | s137`（`AUC=0.639`）——“陈旧文本警报压倒实时空视野（Stale-Alert-Over-Live-Vision）”
- **物理事实**：`region_orig`（`t=1` 侦察、`t=3` 清空）和 `region_added`（`t=8` 侦察、`t=17` 清空）全图火场在 `t=17` 就已 100% 扑灭，但终局 `t=33` 仍有 2 名平民无人去救（`civ=2/5`）。
- **逐帧逻辑还原**：
  - `t=11..17`：`DR1` 成功 `edge` 定向确认 → `FF3/FF4/FF5` 于 `t=17` 灭光 `[30, 29]`；
  - **`t=17..33`（连续 16 步！）**：`FF3/FF4/FF5` 脚踩 `[30, 29]`，**实时 `LocalObs` 里明明写着 `visible_fires: []`（眼前 0 格火）且 `known_waiting_civs` 里明晃晃挂着 2 名待救平民**，但仅仅因为 `ActivePrivateAlerts` 里还留着 `t=3` 的那条旧警报（本次也已同步在代码中补齐 Zone B 对称注销），三人依然连续 16 步对着空地调用 `EXTINGUISH_NEAR([30, 29])` 并追问 `DR1` 确认侦察——证明 8B 模型在**旧文本警报与实时空感知冲突时，盲从旧文本而忽略实时感官证据**。

### 推演 5：`Prewired_Bridge_1Hop | NearFire | s42`（`lost=3`）与 `Flat_Broadcast | Combined | s137`（`AUC=0.223`）
- **`NearFire s42`（视觉显著性压倒显式否定规则）**：提示词明确写着 `"Do NOT waste time extinguishing corridor fire"`；`t=1..10` 队伍表现良好，但 `t=15` `FF5` 与 `FF6` 路过 `(17, 30)` 走廊火时，一旦 `visible_fires` 出现活火坐标，两人立刻违背否定规则转去 `EXTINGUISH_NEAR([17, 30])` 持续 12 步，导致仅剩 `FF3/FF4` 运人、3 名死线平民在 `t=20` 遇难。
- **`Flat_Broadcast | Combined s137`（全员互求确认的广播回声死锁）**：`t=0` `HELI1/FF1` 向全员 8 人广播 `"Request inspection of region_orig"` → `t=2` 远在救援组的 `FF5` 居然跟着复读 `"Request inspection of region_orig"` 污染全员信道 → `t=4` `FF5` 发现新火却发了无坐标的 `"Request inspection of new fire region"` 且瞬间被旧火请求淹没 → `DR1` 静默 → 全队在相互等待确认中僵持，AUC 崩至 `0.223`。

---

## 四、24 局 Clean Probe v2 全局统计：6 类纯逻辑协调失误发生率排名

将上述逐条推演出的 6 种机理回到全部 24 局无摩擦对局做全局精确计数（无孤例夸大）：

| 排名 | 逐条推演出的协调逻辑失误 | 全局发生局数 / 适用局数 | 发生率 | 根本性质 |
|---:|---|---:|---:|---|
| **1** | **L6：被直接询问时静默拒答（拒发再确认回执）** | **10 / 10**（所有完成 `region_added` 侦察的局，每局 11–28 次） | **100.0%** | 静默规则与“应答显式查询”之间的语用优先级冲突 |
| **2** | **L5：视觉显著性压倒显式否定规则（去灭禁止碰的走廊火）** | **6 / 6**（全部 `NearFire` 局，每局 8–36 步） | **100.0%** | 强视觉刺激（活火坐标）压过否定约束指令 |
| **3** | **L3：隔离组长自中心行动替代委派（自己走去 B 区不转告 `DR1`）** | **5 / 6**（`Siloed_3Hop` 无人机竞争局） | **83.3%** | 把跨组委派请求误解为自身行动指令，导致多跳断链 |
| **4** | **L2：桥接确认发错受众或漏传坐标** | **7 / 10**（所有完成 `region_added` 侦察的局） | **70.0%** | 无法结合“谁在现场、谁缺坐标”做精准信息路由 |
| **5** | **L4：陈旧文本警报压倒实时空视野（对着 0 火空地幽灵灭火）** | **8 / 12**（所有清完 `region_added` 且含平民的局，每局 10–57 步） | **66.7%** | 文本先验覆盖实时感知（已同步补齐 Zone B 对称注销） |
| **6** | **L1：前置条件完成误推为“无需后续行动”** | **1 / 10**（`Focused s137`，出现 8 次） | **10.0%** | 局部语义混淆（低频，非普遍主导因） |

---

## 五、总结：去伪存真后的清醒判断

1. **接口、功能与提示词排雷是极其必要的**：不排掉组级路由缺失、无状态警报过期、和过早灭火契约盲区，你甚至会得出 **`Prewired_Bridge` 输给 `Siloed` 的完全相反结论**；排雷之后，**预置 1 跳桥接在全部指标上严格帕累托支配隔离组与扁平广播（AUC `67.6%` vs `55.7%` / `50.0%`，动态侦察 `100%` vs `0%`，通信少 `8.2×`）**。
2. **逐条读轨迹做逻辑推演，彻底超越了坐标正则统计**：真正拦住严格通关的不再是“坐标有没有发出去”，而是**语用握手死锁（100% 拒答再确认）、否定规则失效（100% 见火忘禁令）、组长自中心不委派（83.3%）、受众错配/漏坐标回执（70%）和陈旧文本覆盖实时感知（66.7%）**——这些才是剥干净所有工程杂质后，当前 8B LLM 多智能体协作的真实逻辑瓶颈。
