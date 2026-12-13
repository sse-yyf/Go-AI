# 阶段一技术规格：前置审计、连通性与真实赛历分层 Bradley-Terry 模拟

本规格对应[围棋实证设计](../plans/go_ai_shock_design.md)第七节第 1 步，在估计年度主模型之前完成数据筛选审计、网络连通与跨国桥接核对、分样本有效局数检查，以及基于真实赛历的贝叶斯分层 Bradley-Terry 模拟验证。

## 批次 1A：前置审计与逐局底表（`phase1_audit_20261213`）

### 输入与筛选口径

- **主脚本**：[page_phase1_audit_and_build.py](../../scripts/analysis/page_phase1_audit_and_build.py)
- **原始输入**：`data/raw/go_pro/PAGE/metadata.csv`（98,525 条）、`data/raw/go_pro/PAGE/tournament_annotation_v5.csv`（98,525 条，与 `metadata.csv` 按行一一对应并核验去空白后的 `event` 与 `round` 一致）、`data/raw/go_pro/PAGE/ingame_statistics.h5`（HDFStore 键 `"data"`）。
- **既有参照输入**：`data/interim/go_pro/page_player_roster_2010_2021.csv`、`data/processed/go_pro/page_quarterly_activity_2010_2021.csv`、`data/processed/go_pro/page_player_quarter_full_game_loss.csv`、`data/processed/go_pro/page_player_quarter_move_loss_2010_2021.csv`。
- **时间窗与清洗标记**：截取 `2010 <= year <= 2021` 的 54,431 局，核验 `gameid` 唯一且 `black_player != white_player`。定义五项剔除标记与一项诊断标记：
  1. `flag_missing_winner`：`winner` 不在 `{0, 1}`
  2. `flag_handicap`：`komi <= 0`
  3. `flag_abnormal_ending`：`length < 10` 或非认输对局（`is_resign == 0`）缺失 `score`
  4. `flag_missing_komi_rule`：`komi` 或 `rule` 缺失
  5. `flag_exact_duplicate`：`["year", "month", "day", "black_player", "white_player", "length", "winner", "score"]` 完全重复
  6. `flag_same_day_rematch`（仅作诊断标记，不剔除）：同日同黑白双方多局
  - 未触发前五项标记的对局记为 `clean_game = True`。
- **共同标准条件**：在全期覆盖的 `(rule, komi)` 组合中，选取对局数最多的 `(rule=0, komi=6.5)` 作为共同标准组合 $c^\ast$（约占全窗口 62.2%），按年报告其覆盖率与各规则贴目组合分布。

### 网络连通与分样本有效局数

- **年度活跃与连通分量**：对门槛 $k \in \{5, 3, 10\}$ 与 2010 至 2021 年各年，统计当年干净对局数不少于 $k$ 的棋手，并在双方均达标的干净对局上构建无向图，提取最大连通分量（LCC）。对主门槛 $k=5$，额外计算 LCC 内的跨国对局数与占比、跨国桥接棋手人数、国际赛事（`international == 1`）对局数、剔除国际赛事后的最大连通分量规模，以及各国家或地区（`cn`、`kr`、`jp`、`tw`、`other`）的内部活跃人数与内部 LCC 规模。
- **年度样本构成**：汇总每年主样本与 LCC 棋手的局数分布（均值、中位数、P25、P75、P90）、年龄均值与缺失率、2014 年及以后首次收录棋手占比、2017 年及以后首次收录棋手占比、地区构成与赛事类型构成。
- **逐手聚合与六阶段口径**：流式读取 `ingame_statistics.h5`（每批 500,000 行），先检测并打印表头结构及胜率损失字段（若存在 `lostwinrate`、`lost_winrate`、`winrate_loss` 或 `winrate` 则核验其尺度并同步汇总），随后按黑白双方分别汇总六个阶段的有效手数、`-lostscore` 之和（正数表示损失）以及严重失误数（`-lostscore >= 5.0`）：
  - `full`：第 1 手至终局
  - `opening`：第 1 至 60 手
  - `middle`：第 61 至 120 手
  - `endgame_151`：第 151 手至终局
  - `endgame_181`：第 181 手至终局
  - `endgame_201`：第 201 手至终局
- **既有表一致性强校验**：将新生成的逐人逐局汇总按活跃棋手季度面板聚合，与 `page_player_quarter_full_game_loss.csv` 及 `page_player_quarter_move_loss_2010_2021.csv` 逐行比对，要求误差不超过 `1e-6`。
- **分样本拆分支持度**：按年份与阶段统计年度活跃棋手中至少 1 局有效、至少 2 局有效、同时进入 BT LCC 且至少 2 局有效、跨不同赛事至少 2 局有效，以及在同年前后半年（H1 与 H2）均有有效对局的棋手人数与对局到达率。

### 输出产物

| 输出路径 | 内容 |
|---|---|
| `tables/page_sample_audit_2010_2021.csv` | 逐年与全期筛选计数、异常标记统计与 `(rule, komi)` 覆盖表 |
| `tables/page_annual_network_audit_2010_2021.csv` | 三档门槛下的年度 LCC、跨国桥接与地区内部连通表 |
| `tables/page_annual_composition_2010_2021.csv` | 年度人数、局数、年龄、首次收录年份、地区与赛事构成表 |
| `tables/page_split_sample_support_2010_2021.csv` | 12 年 × 6 阶段的有效局数与整局拆分支持度表 |
| `data/processed/go_pro/page_game_master_2010_2021.csv` | 54,431 局逐局赛况、赛事标注与活跃入样主表 |
| `data/processed/go_pro/page_player_game_decisions_2010_2021.csv` | 108,862 条棋手对局六阶段目损、严重失误率与有效性明细表 |

---

## 批次 1B：真实赛历分层 Bradley-Terry 模拟（`phase1_bt_sim_20261213`）

### 模型设定与推断引擎

- **主脚本**：[page_bt_simulation.py](../../scripts/ratings/page_bt_simulation.py)
- **估计引擎**：采用基于 JAX 加速的 NumPyro NUTS 采样器（向量化双链并行），在 Colab GPU 或多核 CPU 运行。
- **分层模型（第 $t$ 年独立拟合）**：对进入主样本最大连通分量的 $N_t$ 名棋手与干净对局 $g$（$i$ 执黑、$j$ 执白，规则贴目组合为 $c_g$，黑胜为 $Y_g=1$）：
  \[
  z_i \sim N(0,1),\qquad \sigma_t \sim \mathrm{HalfNormal}(s_\sigma),\qquad \theta_{it} = \sigma_t z_i - \frac{1}{N_t}\sum_{k=1}^{N_t}\sigma_t z_k,
  \]
  \[
  b_{t,c} \sim N(0, 0.5^2),\qquad \Pr(Y_g = 1) = \Lambda(\theta_{it} - \theta_{jt} + b_{t,c_g}).
  \]
- **主指标计算**：对联合后验的每一次抽取，计算标准条件 $c^\ast = (\text{rule}=0, \text{komi}=6.5)$ 下的轮换执黑平均预期胜率均方根差距 $D_t$（单位为胜率百分点），同步输出 $b_t=0$ 口径下的 $D_t^{\text{nobias}}$、$\sigma_t$ 及潜在实力的 $P_{90}-P_{50}$ 与 $P_{50}-P_{10}$。主运行先验尺度取 $s_\sigma = 1.0$，收敛门槛为 `max_rhat < 1.02` 与 `divergences == 0`。

### 先验预测与七组模拟情景

- **先验预测检查**：在 2015 年真实 LCC 赛程上比较 $s_\sigma \in \{0.5, 1.0, 1.5\}$（每次 500 次先验抽取），输出 `tables/page_bt_prior_predictive.csv`，核对先验胜率极端值比例与 $D_t$ 分位数。
- **真实赛历模拟参数**：默认固定随机种子 `20261213`，每组情景重复 `--reps 5` 次，每次对 12 年独立跑 `2` 条链（`400` warmup + `400` posterior samples），采用单次重复子进程隔离（每次完成立即释放 JAX 与 LLVM 编译内存）并支持 Google Drive 断点续传，覆盖以下七组情景：
  1. `fixed_individual_skill`：跨 12 年固定每位棋手潜在实力 $\theta_i^\ast \sim N(0, 0.70^2)$，真值 $D_t^\ast$ 随每年真实 LCC 名单变化。
  2. `constant_gap_18`：每年对 LCC 棋手实力精确缩放使真值恒为 $D_t^\ast = 18.0$ 百分点，检验赛程与对局数变化是否制造虚假趋势。
  3. `narrowing_3pp`：2010 至 2015 年真值 $18.0$，2016 至 2018 年线性降至 $15.75$，2019 至 2021 年为 $15.0$（真实变化 $\Delta_D^\ast = -3.0$ 百分点）。
  4. `widening_3pp`：2010 至 2015 年真值 $18.0$，2016 至 2018 年线性升至 $20.25$，2019 至 2021 年为 $21.0$（真实变化 $\Delta_D^\ast = +3.0$ 百分点）。
  5. `misspec_skewed`：固定非正态偏态个人实力（标准化平移对数正态分布，偏度约 1.0），检验正态随机效应对偏态分布的敏感性。
  6. `misspec_form_and_noise`：固定长期实力叠加快照季度 AR(1) 状态波动（$\phi=0.6$，稳态标准差 $0.25$）及分赛事噪声（世界与头衔赛 $\times 1.0$、国内赛 $\times 0.9$、友谊赛 $\times 0.75$）。
  7. `league_only_fixed_skill`：在情景 1 的真实固定实力下，仅保留赛前排定特征较强的联赛对局（`league == 1`）重算 LCC 并重估。

### 输出产物

| 输出路径 | 内容 |
|---|---|
| `tables/page_bt_prior_predictive.csv` | 三档先验尺度在 2015 年赛程上的先验预测分布与极端概率比例 |
| `tables/page_bt_sim_annual_detail.csv` | 各情景、重复、年份的后验中位数、95% 区间、偏差、覆盖率与收敛诊断 |
| `tables/page_bt_sim_summary.csv` | 各情景汇总偏误、RMSE、区间覆盖率与前后变化 $\widehat{\Delta}_D - \Delta_D^\ast$ |
