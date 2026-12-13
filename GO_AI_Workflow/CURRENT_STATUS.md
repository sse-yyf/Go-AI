# GO AI 当前状态

## 最近一次复核

<!-- latest-review --> 2026-12-13 · ACCEPTED · 批次 1B 通过：完成先验预测检查与七组真实赛历分层 BT 模拟，420 次拟合零发散并准确恢复差距变化方向与幅度。 [验收凭据](../quality_reports/checks/phase1_bt_sim_20261213.json)

## 当前进度与边界

- 围棋阶段一前置审计（[1A 凭据](../quality_reports/checks/phase1_audit_20261213.json)）与七组真实赛历分层 Bradley-Terry 模拟（[1B 凭据](../quality_reports/checks/phase1_bt_sim_20261213.json)）已通过验收，即将进入第二阶段年度主模型（$D_t$ 与 $V_t$）估计。[赛程凭据](../quality_reports/checks/schedule_20261213.json) · [文件整理凭据](../quality_reports/checks/layout_20261212.json)
- 围棋使用 PAGE 的 2010 至 2021 年窗口。已有[季度全局目损](../tables/page_quarterly_full_game_loss.csv)、[布局与中盘](../tables/page_quarterly_move_loss_distribution_2010_2021.csv)、[官子](../tables/page_quarterly_endgame_loss.csv)及[年度 WHR](../tables/page_annual_whr_distribution_2010_2021.csv)描述结果。[PAGE 复核凭据](../quality_reports/checks/page_20261212.json)
- 围棋 26 个与麻将 26 个全部 52 个原始文件，以及 3,499 个麻将历史派生文件均已迁移至 Google Drive（清单见[原始数据清单](../data/metadata/raw_data_manifest.json) · [麻将派生清单](../data/metadata/mahjong_imported_derived_manifest.json)），本机保留代码、派生面板（含新增[逐局主表](../data/processed/go_pro/page_game_master_2010_2021.csv)与[六阶段决策表](../data/processed/go_pro/page_player_game_decisions_2010_2021.csv)）、图表及凭据，重计算在 [Colab Notebook](../notebooks/colab_runner.ipynb) 运行。2021 年后的围棋对局尚未并入主样本。
- 年度 Elo 分析与两张季度 Elo 单项图已按要求清理。保留逐局数据、季度分析及目损绘图依赖。[云端迁移凭据](../quality_reports/checks/cloud_migration_20261213.json)
- 麻将拟用 M.League 和天凤。已核对[赛程与账号覆盖](../explorations/mahjong_sample_frame/frame.json)，现有天凤派生表仅覆盖四人凤凰桌半庄。样本门槛、评分和 AI 事件仍在讨论。[核对凭据](../quality_reports/checks/mj_frame_20261213_01.json)

## 研究决定与独立方案

- [围棋实证设计](../quality_reports/plans/go_ai_shock_design.md)采用年度分层 Bradley-Terry 模型与分样本目损协方差，重复交手作核验，保留逐季追赶分析。
- [麻将实证设计](../quality_reports/plans/mahjong_ai_shock_design.md)初稿涵盖竞争实力、原有玩家追赶、决策质量、分项技能、知识传播和入桌后的学习。

AI 因果识别仍需训练权限和分配资料。[研究记忆](../PROJECT_MEMORY.md)
