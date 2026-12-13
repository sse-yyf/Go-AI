# 阶段二技术规格：年度竞争实力差距与局内决策质量差距主模型

本规格对应[围棋实证设计](../plans/go_ai_shock_design.md)第二节、第三节与第六节，规定两项年度主分析的模型设定、稳健性口径、推断方法及输出结构。

## 批次 2A：年度分层 Bradley-Terry 模型（`phase2_bt_main_20261213`）

### 输入与采样设置

- **主脚本**：[page_annual_bt_main.py](../../scripts/ratings/page_annual_bt_main.py)
- **输入数据**：`data/processed/go_pro/page_game_master_2010_2021.csv`、`data/interim/go_pro/page_player_roster_2010_2021.csv`、`data/interim/go_pro/page_active_cohort_2013.csv`
- **推断设置**：使用基于 JAX 的 NumPyro NUTS 采样器（子进程按规格与年份逐一隔离并支持 Google Drive 断点续传），默认随机种子 `20261214`，每年跑 `4` 条向量化链、每条链 `1000` 次预热加 `1000` 次后验采样（共 `4000` 个联合后验样本），`target_accept_prob = 0.85`。

### 主规格与稳健性规格

主模型对第 $t$ 年（2010 至 2021 年）独立估计非中心化零均值分层 Bradley-Terry 模型，先验默认采用 $\sigma_t \sim \mathrm{HalfNormal}(1.0)$、$b_{t,c} \sim N(0, 0.5^2)$，按共同标准条件 $c^\ast = (\text{rule}=0, \text{komi}=6.5)$ 对每次联合后验抽取计算标准化胜率均方根 $D_t$（及 $b_t=0$ 口径下的 $D_t^{\text{nobias}}$、$\sigma_t$、$P_{90}-P_{50}$、$P_{50}-P_{10}$）。

| 规格编号 | 样本与模型设定 | 检验目的 |
|---|---|---|
| `main_k5` | `in_bt_main_5 == 1`，正态技能，$\sigma_t \sim \mathrm{HalfNormal}(1.0)$ | 基准主规格，并同步派生 `common_pre_post`、`cohort2013` 与按 2015 年年龄及经验分层加权的 `std_age_exp` 口径 |
| `thresh_k3` | `in_bt_3 == 1` | 较宽年度活跃门槛敏感性 |
| `thresh_k10` | `in_bt_10 == 1` | 较严年度活跃门槛敏感性 |
| `prior_sigma_05` | `in_bt_main_5 == 1`，$\sigma_t \sim \mathrm{HalfNormal}(0.5)$ | 较紧群体离散度先验敏感性 |
| `prior_sigma_15` | `in_bt_main_5 == 1`，$\sigma_t \sim \mathrm{HalfNormal}(1.5)$ | 较宽群体离散度先验敏感性 |
| `student_t_df5` | `in_bt_main_5 == 1`，自由度 5 的学生 t 分布随机效应 | 重尾与非正态实力分布敏感性 |
| `no_intl_events` | 剔除 `international == 1` 后重算年度活跃与 LCC | 剔除国际赛事与疫情断航影响 |
| `nation_cn`、`nation_kr`、`nation_jp` | 各国内部同国籍对局重算活跃与 LCC | 分国家或地区检验趋同路径 |
| `continuous_series` | 仅保留在 2010 至 2015 年及 2019 至 2021 年均有出现且至少跨越 8 个年份的赛事系列 | 赛事覆盖连续性检验 |
| `league_only` | 仅保留 `league == 1` 的联赛对局重算 LCC | 赛前排定赛程检验 |

### 留出预测与时期对比

- **80/20 时序留出检验**：对 `main_k5` 每年按 `(date, gameid)` 排序取前 80% 对局拟合训练期 LCC 模型，在后 20% 双方均处于训练 LCC 且规则贴目组合已观测的对局上计算黑胜预测概率，输出 Brier 分数、对数损失、准确率、逻辑回归校准截距与斜率。
- **时期对比表**：直接基于各年独立后验抽取构造联合对比样本，报告前期均值（2010 至 2015 年）、扩散期均值（2016 至 2018 年）、后期均值（2019 至 2021 年）、后期减前期 $\Delta_D$ 及其 95% 可信区间与小于零的后验概率、仅保留 2019 年对比、前期线性外推偏离值，以及 2013 至 2015 年对比 2010 至 2012 年的前期伪变化检验。

### 输出产物

| 输出路径 | 内容 |
|---|---|
| `tables/page_annual_bt_estimates.csv` | 12 组规格 × 12 年的后验中位数、95% 可信区间与收敛诊断（含 `main_k5` 三项构成控制口径） |
| `tables/page_annual_bt_holdout.csv` | `main_k5` 年度 80/20 时序留出预测准确率与校准指标 |
| `tables/page_annual_bt_contrasts.csv` | 各规格与衍生口径的时期均值、$\Delta_D$、2019 年单年、线性外推偏离及前期伪对比 |

---

## 批次 2B：年度整局拆分样本目损协方差（`phase2_vt_main_20261213`）

### 输入与核心估计量

- **主脚本**：[page_annual_split_covariance.py](../../scripts/decisions/page_annual_split_covariance.py)
- **输入数据**：`data/processed/go_pro/page_player_game_decisions_2010_2021.csv`、`data/processed/go_pro/page_game_master_2010_2021.csv`、`data/interim/go_pro/page_player_roster_2010_2021.csv`、`data/interim/go_pro/page_active_cohort_2013.csv`
- **整局拆分协方差**：对当年满足活跃门槛且在相应阶段至少有 2 局有效着手的棋手，先计算每位棋手该阶段各局每手平均指标，再随机将每位棋手有效对局均分进互不重叠的 A、B 两组（整盘棋留在同一组），计算跨棋手样本协方差 $\operatorname{Cov}_i(\bar L^A_{it}, \bar L^B_{it})$。主表同时报告 `200` 次平衡随机拆分均值 `v_t_mc`、拆分标准差 `v_t_split_sd`，以及解析无穷拆分极限 `v_t_exact`，并在主运行中核对二者差值位于蒙特卡洛抽样误差范围之内。

### 误差相关性核验、推断与稳健性规格

- **分块拆分**：除主规格按整局随机拆分外，补充 `event_block_split`（对至少有 2 个不同 `event` 的棋手，100 次随机把赛事整块分成两组，保持同一赛事全部对局同组）与 `half_year_split`（上半年 H1 与下半年 H2 各至少 1 局有效对局的棋手，计算半年均值协方差），检验共同对手、番棋与短期状态相关对 $V_t$ 的影响。
- **重抽样推断**：默认采用以 `(year, event)` 为单元的整赛事块自助法（`500` 次重抽样，固定种子 `20261214`，保留每盘对局的黑白双方），同时在 `full` 与 `middle` 主阶段附报以棋手为单元的自助法区间作对照。
- **主次指标与稳健性口径**：主指标 `mean_loss` 覆盖全部 6 个阶段（`full`、`opening`、`middle`、`endgame_151`、`endgame_181`、`endgame_201`），辅助指标 `mean_wr_loss`（胜率损失百分点）与 `blunder5_rate`（单手损失至少 5 目的比例）覆盖 `full`、`opening`、`middle`、`endgame_181`，稳健性切片覆盖 `bt_lcc_matched`、`reached_120_only`、`common_cohort2013`、`continuous_series`、`domestic_only`、`equal_5_games`（对有效局数不少于 5 局者随机抽取 5 局重复 50 次取均值）、`thresh_k3` 与 `thresh_k10`。

### 输出产物

| 输出路径 | 内容 |
|---|---|
| `tables/page_annual_vt_estimates.csv` | 各规格、阶段与指标的年度均值、原始方差、分位差、$V_t$、拆分波动与 95% 自助法区间 |
| `tables/page_annual_vt_contrasts.csv` | 各规格的后期减前期 $\Delta_V$ 与 $\Delta_{\text{mean}}$、2019 年单年、线性外推偏离及前期伪对比 |
| `Figures/checks/page_annual_vt_main.png` | 年度棋手每手平均目损与跨样本协方差 $V_t$ 诊断图 |
