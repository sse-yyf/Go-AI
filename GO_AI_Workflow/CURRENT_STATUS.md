# GO AI 当前状态

## 最近一次复核

<!-- latest-review --> 2026-12-13 · ACCEPTED · 完成路线二迁移：修复 Git 换行符并清理本机 32 GB 原始数据副本，全部 26 个文件已在云端通过 SHA-256 校验。 [验收凭据](../quality_reports/checks/cloud_migration_20261213.json)

## 当前进度与边界

- [赛程可行性表](../tables/page_schedule_support.csv)已核对对阵条件与覆盖。待做真实赛历模拟和分样本有效局数检查，两项新主模型尚未估计。[赛程凭据](../quality_reports/checks/schedule_20261213.json) · [文件整理凭据](../quality_reports/checks/layout_20261212.json)
- 围棋使用 PAGE 的 2010 至 2021 年窗口。已有[季度全局目损](../tables/page_quarterly_full_game_loss.csv)、[布局与中盘](../tables/page_quarterly_move_loss_distribution_2010_2021.csv)、[官子](../tables/page_quarterly_endgame_loss.csv)及[年度 WHR](../tables/page_annual_whr_distribution_2010_2021.csv)描述结果。[PAGE 复核凭据](../quality_reports/checks/page_20261212.json)
- `PAGE`、`CWI`、`Shin_2023` 与 `Go Ratings` 全部 26 个原始文件（约 32 GB）已迁移至 Google Drive（清单见[原始数据清单](../data/metadata/raw_data_manifest.json)），本机仅保留代码、16 MB 派生面板、图表及凭据，重计算在 [Colab Notebook](../notebooks/colab_runner.ipynb) 运行。2021 年后的对局尚未并入主样本。
- 年度 Elo 分析与两张季度 Elo 单项图已按要求清理。保留逐局数据、季度分析及目损绘图依赖。麻将两组仍待确定数据源及分析口径。

## 研究决定与独立方案

年度主分析采用分层 Bradley-Terry 模型与分样本目损协方差，重复交手作核验，保留逐季追赶分析。AI 因果识别仍需训练权限和分配资料。[围棋实证设计](../quality_reports/plans/go_ai_shock_design.md) · [研究记忆](../PROJECT_MEMORY.md)
