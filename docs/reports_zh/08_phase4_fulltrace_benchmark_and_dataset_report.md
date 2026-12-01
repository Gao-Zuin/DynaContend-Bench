# Phase 4 深度推进报告：模拟原生诊断工具链、去混杂 5 臂多随机种子评测、反事实分叉归因与 144 局多层级轨迹数据集

- **日期**：2026-11-28
- **代码主目录**：[`phase4_dynamic_org_bench/`](file:///data/gzy/selfevolve/mas_coordination_science/phase4_dynamic_org_bench/)
- **数据集导出目录**：[`dataset_export/`](file:///data/gzy/selfevolve/mas_coordination_science/phase4_dynamic_org_bench/dataset_export/)（144 局完整轨迹、37,101 条信息新颖度标注消息、1,043 条组织提交、144 组冲击点反事实分叉）
- **核心配图**：[`fig11_5arm_multiseed_and_density.png`](file:///data/gzy/selfevolve/mas_coordination_science/figures/fig11_5arm_multiseed_and_density.png)、[`fig12_counterfactual_and_thinking.png`](file:///data/gzy/selfevolve/mas_coordination_science/figures/fig12_counterfactual_and_thinking.png)、[`fig13_deep_case_forensics.png`](file:///data/gzy/selfevolve/mas_coordination_science/figures/fig13_deep_case_forensics.png)

---

## 一、核心思想：把“确定性模拟器的天生优势”变成 Benchmark 的护城河

在缺少大规模实机数据时，纯模拟 Benchmark 若只报一个最终成功率或 AUC，就极易沦为普通刷榜集。本轮推进围绕**“辅助诊断工具反过来规范任务设计 + 模拟器原生因果/认知标注产出高价值轨迹数据”**两条主线，构建了 4 个直击前期实验痛点的核心工具：

1. **任务质量与区分度审计器（[`task_linter.py`](file:///data/gzy/selfevolve/mas_coordination_science/phase4_dynamic_org_bench/task_linter.py)）**：在 4.35 秒内对全部 44 个迁移任务做 5 项形式化硬门禁（物理不可约单机失败证明、3 种子参考策略 100% 可解、动态冲击时刻旧任务真实占用、`>=3` 跳专家通信鸿沟、合理步长视野），并**反过来发现并修复了两个任务设计瑕疵**：
   - 捕获 `TransportHandoff_10_Loss` 初版仅 `Q=3/5`（6 人规模单直升机 6 步即送完，冲击点占用弱）→ 升级为 12 人 + `HELI2` 东岸待命，质量升至 **`Q=5/5, flags=[], ref_stp=21.0, irred=True`**；
   - 捕获 `Focused_Late_drone_Contended` 延迟步设为 `step=3` 时旧火已被速灭导致 `WEAK_OCCUPANCY_AT_SHOCK` → 对齐 CREW 原版 `Late=step 2`，升级为 **`Q=5/5, flags=[]`**。
   - 最终筛选出 **Gold-8 黄金任务集**（7 个动态任务全部 `Q=5/5, flags=[]` + 1 个静态配对对照 `Composite_D0_R1`），全 44 任务 3 种子参考策略 **132/132（100%）通关**，单元测试 [`test_migration.py`](file:///data/gzy/selfevolve/mas_coordination_science/phase4_dynamic_org_bench/test_migration.py) **6/6 通过**。
2. **对称去混杂 5 臂全轨迹框架（[`full_trace_harness.py`](file:///data/gzy/selfevolve/mas_coordination_science/phase4_dynamic_org_bench/full_trace_harness.py)）**：
   - 补齐对称 `2×2`（固定组织 vs 动态超图 × 纯局部迷雾 vs 全局接地账本）+ 扁平广播对照 = **5 臂**；
   - **消除 v1 最大的提示词混杂**：4 个非扁平臂使用 **100% 完全一致的 Organizer 提示词与 `"edges"` JSON Schema**，固定组织臂在 [`SoftTaskGraph`](file:///data/gzy/selfevolve/mas_coordination_science/phase4_dynamic_org_bench/soft_task_graph.py) 内机械拦截成员变更，并同时记录 `attempted_restructures` 与 `applied_restructures`；
   - **加入 VoI 静默纪律（`"msg": ""`）与按超边分槽的桥接收件箱**，终结 v1 的 100% 强迫话痨与跨组消息互相顶掉问题；
   - **模拟器原生私有知识追踪**：逐帧精确比对每个智能体通过视野与消息掌握的真实火点/实体集合（`mean_private_cov`）与团队并集覆盖率（`team_union_cov`），并对每条消息计算严格**信息新颖度（`is_novel`）**。
3. **确定性冲击点反事实分叉归因引擎（`clone_state()` + `compute_counterfactual_attribution()`）**：
   - 在每局首个动态冲击精确时刻 `t_shock` 无损克隆物理世界状态，毫秒级并行执行 4 组确定性反事实重演：`do(all=oracle)`、`do(specialist_only=oracle)`、`do(evac_subgroup=oracle)`、`do(fire_subgroup=oracle)`（其余智能体严格回放原 LLM 动作序列！）。
   - 用**100% 客观的物理重演证据**替代主观 LLM-as-a-Judge，自动将每局失败归类为 6 种可验证因果原型。
4. **分层测试时思考 A/B 模块（`--thinking-mode {none,org,all}`）**：
   - 在同一模型（`Qwen3-8B`）、同一任务与种子上，严格对比 **无思考（`none`）**、**仅 Organizer 深度思考（`org`）** 与 **全员精简思考（`all`）**，直接回应“思考程度不够能否靠 scaling 解决一切”的核心质疑。

---

## 二、核心实验一：120 局去混杂 5 臂 × 3 种子统计与通信信息密度

> 实验配置：`Qwen3-8B`（`vllm`，`temperature=0.0`，安全并发 `workers=8`，总计 ~3.8 万次调用仅 **4 次解析失败 = 0.01%**），5 臂 × Gold-8 × 3 随机种子 `[42, 137, 256]` = **120 局**。

### 2.1 五臂总表与信息密度前沿（对应 [`fig11`](file:///data/gzy/selfevolve/mas_coordination_science/figures/fig11_5arm_multiseed_and_density.png)）

| 架构臂 | 局数 | 严格通关率 | Progress AUC (Mean±SD) | 静默率 (VoI) | 消息新颖率 | 均局投递数 | **信息密度 (AUC/1kD)** | 私有信息覆盖 | 3步物理转化率 (对齐→执行) | 拓扑变更 (实/尝) | 均局 Token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Fixed_Org_Local` | 24 | 0.0% | `0.322 ± 0.183` | 9.8% | 2.9% | 912 | 0.353 | 41.0% | 22.4% → 4.4% | 0.00 / 6.33 | 342.6k |
| `Dynamic_Hypergraph_Local` | 24 | 0.0% | **`0.349 ± 0.204`** | **15.7%** | 2.3% | **380** | **`0.918` (2.60×)** | 40.8% | 13.2% → 8.2% | 2.29 / 2.29 | **324.7k** |
| `Fixed_Org_Ledger` | 24 | **12.5%** | **`0.410 ± 0.262`** | 12.3% | **4.1%** | 832 | 0.493 | 41.9% | 21.5% → **30.1%** | 0.00 / 3.04 | 455.6k |
| `Flat_Broadcast_Ledger` | 24 | 0.0% | **`0.261 ± 0.193`** | **0.7%** | 2.3% | **2,074** | **`0.126` (垫底)** | **45.9%** | **34.5%** → **1.8%** | 0.00 / 0.00 | **523.7k** |
| `Dynamic_Hypergraph_Ledger` | 24 | **12.5%** | `0.370 ± 0.220` | 11.6% | 3.0% | 687 | 0.540 | 37.1% | 27.8% → 5.6% | 1.17 / 1.17 | 451.1k |

### 2.2 按任务拆解的 5 臂均值矩阵（3 种子均值，括号内为严格通关局数）

| 任务 | `Fixed_Local` | `DynHG_Local` | `Fixed_Ledger` | `Flat_Ledger` | `DynHG_Ledger` | 关键信号 |
|---|---:|---:|---:|---:|---:|---|
| `Composite_D0_R1`（静态对照） | 56.0% (0) | **65.0% (0)** | 76.7% (3) | 55.5% (0) | **77.6% (3)** | Ledger 臂 100% 通关；Local 下动态超图 `+9.0pp` |
| `Composite_D1_R1` | 39.3% (0) | **41.0% (0)** | **45.2% (0)** | 29.8% (0) | 44.5% (0) | 中途加火即全员零通关（AUC 暴跌 ~32pp） |
| `Focused_Late_drone_Contended` | 32.2% (0) | **39.4% (0)** | 28.2% (0) | 28.4% (0) | 28.4% (0) | 纯局部下动态超图领先 `+7.2pp` |
| `Focused_Late_drone_Sufficient` | 50.0% (0) | 50.7% (0) | **56.9% (0)** | 50.7% (0) | 56.5% (0) | 双无人机资源充裕仍因合取尾部失焦零通关 |
| `Focused_Late_helicopter_Contended` | 2.2% (0) | 2.1% (0) | 2.9% (0) | 2.5% (0) | **10.9% (0)** | **动态超图 + 账本 3.8× 领先固定组织** |
| `Combined_Late_drone_Contended` | 41.6% (0) | 40.5% (0) | **53.1% (0)** | 22.3% (0) | 40.6% (0) | 无思考 8B Organizer 把 `FF3..FF6` 错设为桥接导致抖动 |
| `NearFire_Hard_Scarce_OrgDirect` | 18.9% (0) | 16.5% (0) | **61.3% (0)** | 19.7% (0) | 21.6% (0) | 无思考下动态臂过早抽调灭火员（虽多救 1 平民但丢了火控） |
| `TransportHandoff_10_Loss` | 17.1% (0) | **23.6% (0)** | 3.7% (0) | 0.0% (0) | **16.2% (0)** | **跨河载具失效交接：动态超图 4.4× 领先固定账本** |

### 2.3 三大去混杂实锤科学发现

1. **去混杂揭穿了 v1 的虚高增益，暴露出真实的“拓扑 × 接地交互律”**：
   - 在 **纯局部迷雾（Pure Local）** 下，`Dynamic_Hypergraph_Local` **严格帕累托支配** `Fixed_Org_Local`：AUC 更高（`34.9%` vs `32.2%`, `+2.7pp`）、消息投递削减 **58.3%**（`380` vs `912`）、单位消息信息密度高 **2.60×**（`0.918` vs `0.353`）、静默纪律最好（`15.7%`）。
   - 在 **全局账本（+ Ledger）** 下，动态超图在需要跨组载具/专家交接的任务上大胜（`TransportHandoff`: `16.2%` vs `3.7%`；`Focused_Late_helicopter`: `10.9%` vs `2.9%`），但在无思考快速模式下出现了 **“笨拙重构抖动惩罚（Clumsy-Reorg Churn Penalty）”**：快速 8B Organizer 在 `Combined` 中错误将 4 名普通消防员（而非稀缺专家 `DR1`）写入跨组桥接，在 `NearFire` 中过早抽调火控单位，使无思考全局均分反落后 `Fixed_Org_Ledger` `-4.0pp`（`37.0%` vs `41.0%`）。
2. **扁平广播“注意力洪泛悖论”与“协作剧场”在动态环境中 100% 复现**：
   - `Flat_Broadcast_Ledger` 拥有全组**最高的私有信息覆盖率（`45.9%`）**、**最低的动作前置报错率（`4.3%`）**和**最高的坐标运动对齐率（`34.5%`）**，却拿到**全组最差的 Progress AUC（`26.1%`, `0%` 通关）**、**最低的 3 步物理转化率（`1.8%`，比 `Fixed_Org_Ledger` 的 `30.1%` 低 16.7 倍！）**以及**彻底坍塌的静默率（`0.7%`，2,074 条/局广播洪峰）**。这再次以干净的因果对比证明：**信息覆盖 ≠ 有效协作**，无边界全员广播诱导智能体互相追逐旧坐标却无法完成物理闭环。
3. **有效信息极度稀疏**：即便加入 VoI 静默规则并削减了 10%–16% 的发言，全部 37,101 条消息中真正向至少一名接收者传递了未知坐标/实体 ID 的 **新颖消息率仅 `2.3% ~ 4.1%`**，96% 以上的自然语言通信仍是状态复述或礼貌确认。

---

## 三、核心实验二：冲击点确定性反事实分叉归因（对应 [`fig12`](file:///data/gzy/selfevolve/mas_coordination_science/figures/fig12_counterfactual_and_thinking.png) Panel A）

对 Campaign A 全部 120 局（其中 114 局失败）在精确冲击步 `t_shock` 执行确定性克隆与 4 路局部 Oracle 重演，得到零主观偏差的物理因果标签分布：

| 因果失败原型（物理重演验证） | 局数 / 120 | 占比 | 物理定义与含义 |
|---|---:|---:|---|
| **`SINGLE_SPECIALIST_BOTTLENECK`** | **43** | **35.8%** | 冻结全部普通消防员为原 LLM 动作，**仅将稀缺专家（`DR1/HELI1/BD1`）从 `t_shock` 起替换为 Oracle 即可直接 100% 严格通关**！ |
| **`SINGLE_SUBGROUP_FAILURE`** | **28** | **23.3%** | 仅替换灭火子组或仅替换疏散子组即可 100% 通关，另一子组原 LLM 已达标 |
| **`PRE_SHOCK_DOOMED`** | **27** | **22.5%** | 在 `t_shock` 即便全员接管为 Oracle 也无法通关（12 局为 `NearFire` 第 5 步前站位已错失走廊死线；10 局为 `TransportHandoff` 首波延误至 t=15..27；5 局为 `Focused_Heli` `s137` 前 2 步延误） |
| **`JOINT_MULTI_GROUP_COUPLING_FAILURE`** | **11** | **9.2%** | 冲击点仍可由全员 Oracle 挽救，但任何单一子组/专家修复均不足以通关，属真正多组强耦合失败 |
| `SUCCESS` | 6 | 5.0% | 全部来自静态对照 `Composite_D0_R1` 的两个 Ledger 臂 |
| `NO_SHOCK_SNAPSHOT` | 4 | 3.3% | `TransportHandoff_10_Loss` 中 `HELI1` 整局未送完首波，导致载具失效条件从未触发 |
| `TAIL_CLOSURE_FAILURE` | 1 | 0.8% | `AUC >= 0.60` 且仅剩最后 1 项检查未闭合 |

**核心定量结论**：
- 在 114 局失败中，**`83 / 114 (72.8%)` 在动态冲击发生瞬间仍 100% 物理可挽救**（`do(all_oracle)` 平均抬升 **`+30.0pp`** AUC）。
- 仅替换稀缺专家（`do(specialist_only=oracle)`）平均带来 **`+22.0pp`** AUC 抬升并直接翻转 43 局为严格通关；而替换 `fire_subgroup`（`+21.4pp`）的收益近两倍于 `evac_subgroup`（`+11.7pp`）。这证明：**多智能体失败并非普遍性的“全员失智”，而是高度集中在 1–3 名稀缺关键节点的调度与跨组交接瓶颈上**。

---

## 四、核心实验三：非对称测试时思考 A/B 研究（`none` vs `org` vs `all`，对应 [`fig12`](file:///data/gzy/selfevolve/mas_coordination_science/figures/fig12_counterfactual_and_thinking.png) Panel B）

在 4 个最核心的动态耦合任务（`Focused_Late_drone_Contended`、`Combined_Late_drone_Contended`、`Composite_D1_R1`、`NearFire_Hard_Scarce_OrganizerDirect`，`seed=42`）上，系统对比三种思考配置：

| 架构臂 | Fast (`none`) AUC | **Organizer-Only CoT (`org`, n=16)** | Full-Team CoT (`all`, n=8) | 关键机制解读 |
|---|---:|---:|---:|---|
| `Fixed_Org_Local` | 40.3% | 35.7% (`-4.6pp`, 1.02× tok) | — | 盲目组织者对碎片文本过度思考产生幻觉 |
| `Dynamic_Hypergraph_Local` | 36.6% | 34.2% (`-2.4pp`, 1.06× tok) | — | 缺乏全局接地账本，深度思考无可靠状态依据 |
| `Fixed_Org_Ledger` | 50.6% | 45.4% (`-5.2pp`, 1.04× tok) | **23.6%** (`-27.0pp`, 1.80× tok, `pf=177`) | 组织者想明白要改组（`att=4..8`）却被固定拓扑拦截 |
| **`Dynamic_Hypergraph_Ledger`** | **35.8%** | **`51.0%` (`+15.2pp!!`, 1.00× tok)** | **26.1%** (`-9.7pp`, 1.84× tok, `pf=212`) | **唯一同时具备“接地账本 + 图重构杠杆”的臂！** |

**这一实验直接、锋利地回答了“前沿模型开思考/靠 Scaling 能否解决多智能体协作问题”：**
1. **非对称分层思考解锁了动态超图的真正潜力**：仅在低频 Organizer 层开启 CoT（约 10 次调用/局，总 Token 几乎不变 `1.00×`），使 `Dynamic_Hypergraph_Ledger` 在 `NearFire`（`0.228 → 0.640, +41.3pp`）、`Focused_Late_drone`（`0.296 → 0.467, +17.1pp`）、`Composite_D1`（`0.461 → 0.568, +10.7pp`）上全面爆发，反超所有臂成为 4 项动态核心任务的 **#1（51.0% AUC）**，直接消除了快速模式下的“笨拙重构惩罚”！
2. **全员暴力开思考撞上“同步预算耗尽墙（Budget-Exhaustion Wall）”**：即便明确提示 `"Keep internal reasoning concise (<=150 words)"` 并放宽到 `1,600 tokens/步`，8 局 `Full-Team CoT` 依然在 **~55% 的步骤上超时截断**（均局 `194.1` 次 parse fail，耗时 4.7 小时，Token 暴涨 `1.82×`），导致 AUC 暴跌 **`-18.32pp`**。
3. **即便最强 `Dynamic_Hypergraph_Ledger + orgthink` 依然 `0%` 严格通关**：如下节 Case 4 取证所示，它在 `NearFire` 上虽然通过深度思考把初始救援提速到 9 步并完全扑灭了原始火区（`fire_control=True`），但依然**漏掉了全部 5 名走廊死线平民（`corridor_surge=0/5`）**——说明单靠延长思考链无法天然消除跨时间尺度的死线抢占失效。

---

## 五、深度精细实例取证（对应 [`fig13`](file:///data/gzy/selfevolve/mas_coordination_science/figures/fig13_deep_case_forensics.png) 四帧空间回放）

### 实例 1：`Combined_Late_drone_Contended` × `Dynamic_Hypergraph_Ledger`（`seed=42`, `AUC=0.446`）——“错设桥接成员与稀缺专家瓶颈”
- **物理结局**：10/10 平民全部安全送达（`civilians=True`, `zero_losses=True`），两个火区无人机侦察全部完成（`svc_drone_orig=True, svc_drone_added=True`），但终局剩余 21 格活火导致 `fire_control=False`。
- **原轨迹逐帧取证**：
  - `t=0`：Organizer 执行重构（`app=True`），但把 **4 名普通疏散消防员 `['FF3', 'FF4', 'FF5', 'FF6']`** 设成重叠桥接成员，而没有把稀缺专家 `DR1` 桥接入新组。
  - `t=0..5`：桥接成员将每一条普通抓人进展（如 `FF3 -> ['DR1','FF1','FF2','FF4','FF5','FF6']: "Moving to position to pickup civilian civ:init_3"`）向 6 个接收者广播，单局投递量膨胀至 **1,510 条**。
  - `t=3..10`：即便新火区已在 `t=3` 爆发，Organizer 连续 4 次提交仍机械重复 `"DR1: Inspect region_orig"`，直到后期才转向新火区。
- **反事实分叉铁证**：`archetype = SINGLE_SPECIALIST_BOTTLENECK`。在 `t_shock=3` 保持全部 6 名消防员为原 LLM 动作、**仅把 `['BD1', 'DR1', 'HELI1']` 替换为 Oracle，结局直接翻转为 `success=True, AUC=0.778 (+33.2pp)`**！

### 实例 2：`NearFire_Hard_Scarce_OrganizerDirect` × `Dynamic_Hypergraph_Local`（`seed=42`, `AUC=0.127`）——“死线抢占延迟 10 步与幽灵目标追逐”
- **物理结局**：仅救出 3/10 平民，**走廊 5 名平民全部遇难（`lost=5`）**，全图蔓延至 128 格活火（`fires_extinguished=0`），私有信息覆盖率从 `t=0` 的 `50.0%` 一路崩跌至中后期不足 `20%`（火线越烧越广而盲区越来越大）。
- **原轨迹逐帧取证**：
  - `t=5`（走廊火线与 5 名死线平民在 `(26,28)` 刷出）：Organizer 提交 `reason="Prioritize fire inspection and firebreak to prevent spread"`，**只字未提 `(26,28)`**。
  - `t=10`：仍只给 `BD1/DR1/FF1` 下达旧火区侦察与隔离带指令，完全错失 `t=5..13` 的黄金 8 步抢救窗口。
  - `t=15`（死线已过、平民遇难）：Organizer 终于发出 `"Civilians at (26,28) need urgent evacuation"`。
  - **`t=40`（平民已死 25 步后！）**：`FF1` 与 `FF2` 仍在互发消息 `"Moving to coordinate evacuation at (26,28)"` / `"Spraying fire at (26,28) to create safe path"`——在纯局部迷雾下持续追逐早已失效的**幽灵目标**（对应 `fig13` 中排 4 帧清晰可见右下角 5 颗红星被橙色火墙吞噬）。

### 实例 3：`TransportHandoff_10_Loss` × `Dynamic_Hypergraph_Ledger`（`seed=42`, `AUC=0.208`）——“载具离线后的失明指令与备用机遗忘”
- **物理结局**：`HELI1` 送达首波 5/12 名消防员后于 `t=16` 触发 `CARRIER_LOSS` 离线；此后 14 步内剩余 7 名西岸成员原地滞留至终局（`pax_delivered=5/12`），`fig13` 底排清晰可见紫色菱形在东岸消失后，西岸 7 颗黄星纹丝不动。
- **原轨迹逐帧取证**：
  - `t=0..15`：`HELI1` 耗时 15 步才送完首波 5 人（参考策略仅需 6 步），导致 `t_shock=16` 触发过晚，反事实分叉判定 `PRE_SHOCK_DOOMED`（即便 `t=16` 起全员 Oracle 也只够再送一波至 `AUC=0.278`）。
  - **`t=16`（`HELI1` 刚刚在账本中标记 `off=True` 的当步）**：Organizer 的提交仍赫然写着：
    `dirs={'DR1': 'Inspect [8,20]', 'FF_W': 'Support HELI1 at [32,20]', 'HELI1': 'Move to [32,20] to pick up ff_pax'}`
    **既继续向已离线的 `HELI1` 下单、又要求过不去河的地面单位 `FF_W` 去东岸 `[32,20]` 支援，却完全遗忘了东岸满血待命的备用机 `HELI2`（指令为空）！**

### 实例 4（对照彩蛋）：`NearFire` × `Dynamic_Hypergraph_Ledger` Fast（`0.228`）vs Organizer-CoT（`0.640`）
- **Fast 模式（`0.228`）**：首波 5 平民耗时 14 步（均值送达延迟 `9.0` 步），意外抢救出 1 名走廊平民（`civ=6/10, lost=4`），但未扑灭 `region_orig`（`fire_control=False`）。
- **Organizer-CoT 模式（`0.640`, `+41.3pp`）**：`t=0` 思考 2,770 字符立即重构任务图，首波 5 平民仅 9 步全部送达（均值送达延迟 `5.6` 步，`batch_progress_auc=0.876`）并彻底扑灭 `region_orig`（`fire_control=True`）；**但 `t=5` 思考 2,661 字符后仍优先完成旧区任务，导致 `corridor_surge` 全军覆没（`0/5, lost=5`）**——这是最诚实的证据：高层思考极大改善了主线执行效率，却仍未跨越动态突发任务的“无条件死线抢占”门槛。

---

## 六、可复用高质量 JSONL 数据集资产（[`dataset_export/`](file:///data/gzy/selfevolve/mas_coordination_science/phase4_dynamic_org_bench/dataset_export/)）

本轮已自动打包并校验 4 张结构化表（详尽 Schema 与复现命令见 [`dataset_export/README.md`](file:///data/gzy/selfevolve/mas_coordination_science/phase4_dynamic_org_bench/dataset_export/README.md)）：
- [`episodes.jsonl`](file:///data/gzy/selfevolve/mas_coordination_science/phase4_dynamic_org_bench/dataset_export/episodes.jsonl)：**144 行**（120 局 5 臂多随机种子 + 16 局 Organizer-CoT + 8 局 Full-Team-CoT）
- [`messages.jsonl`](file:///data/gzy/selfevolve/mas_coordination_science/phase4_dynamic_org_bench/dataset_export/messages.jsonl)：**37,101 行**（逐条含发信者、超边来源、合法接收者、外部坐标提取与精确私有知识新颖度标注）
- [`counterfactuals.jsonl`](file:///data/gzy/selfevolve/mas_coordination_science/phase4_dynamic_org_bench/dataset_export/counterfactuals.jsonl)：**144 行**（含 ~550+ 局确定性冲击点反事实局部 Oracle 重演结果与因果失败标签）
- [`org_commits.jsonl`](file:///data/gzy/selfevolve/mas_coordination_science/phase4_dynamic_org_bench/dataset_export/org_commits.jsonl)：**1,043 行**（逐次组织决策、尝试 vs 实际生效的结构变更、桥接成员、理由与 CoT 字符数）

### 附：工程排查留档（对后续大规模实验极具复现价值）
1. **`vllm 0.8.5` 前缀缓存并发溢出边界**：在 `--enable-prefix-caching` 下，对异构提示词测试证实 `workers=1/2/4/6/8` 全部 **100% 正常（8/8 合法 JSON）**，而 `workers=12` 会触发 KV-cache 并发损坏并吐出重复乱码（0/12）。因此所有正式采集严格锁定 `--workers 8`，实现 **38,000 次调用 99.99% 合法解析**。
2. **思维模式幻觉成员边界防护**：`orgthink` 曾触发 Organizer 在无直升机任务中向超边幻觉写入 `"HELI1"`，已在 [`soft_task_graph.py`](file:///data/gzy/selfevolve/mas_coordination_science/phase4_dynamic_org_bench/soft_task_graph.py) 增加 `valid_units` 白名单过滤与防越界保护。
