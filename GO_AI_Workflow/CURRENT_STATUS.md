# GO AI 当前状态

## 最近一次复核

<!-- latest-review --> 2026-12-12 · SNAPSHOT · 已核对本机文件位置，CWI 和 Shin 数据按来源归位。两批快照已覆盖现有 19 个脚本、7 张表、7 张图和围棋方案。 [验收凭据](../quality_reports/checks/layout_20261212.json)

## 当前进度与边界

- 围棋使用 PAGE 的 2010 至 2021 年窗口。已有[季度全局目损](../tables/page_quarterly_full_game_loss.csv)、[布局与中盘](../tables/page_quarterly_move_loss_distribution_2010_2021.csv)、[官子](../tables/page_quarterly_endgame_loss.csv)及[年度 WHR](../tables/page_annual_whr_distribution_2010_2021.csv)描述结果。[PAGE 复核凭据](../quality_reports/checks/page_20261212.json)
- [CWI 棋谱](../data/raw/go_pro/CWI/)、[Shin 数据](../data/raw/go_pro/Shin_2023/)和 [Go Ratings 快照](../data/raw/go_pro/goratings_snapshots/)供补充核对。2021 年后的对局尚未并入主样本。
- 年度 Elo 分析与两张季度 Elo 单项图已按要求清理。保留逐局数据、季度分析及目损绘图依赖。麻将两组仍待确定数据源及分析口径。

## 研究决定与独立方案

保留开放进入的季度样本。评级分差受累计局数和样本构成影响，主指标和 AI 事件的识别方案待定。详见[围棋实证设计草案](../quality_reports/plans/go_ai_shock_design.md)及[研究记忆](../PROJECT_MEMORY.md)。
