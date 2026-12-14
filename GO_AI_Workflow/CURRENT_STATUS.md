# GO AI 当前状态

## 最近一次复核

<!-- latest-review --> 2026-12-14 · ACCEPTED · 修复天凤坏谱跨编码器隔离与年末局数核账，重建笔记本并通过 2010 坏谱回归及 68 场双精度试跑复核。 [验收凭据](../quality_reports/checks/yaku_fast_20261214_02.json)

## 当前进度与边界

- 围棋阶段一（[1A](../quality_reports/checks/phase1_audit_20261213.json) · [1B](../quality_reports/checks/phase1_bt_sim_20261213.json)）与阶段二（[$D_t$](../quality_reports/checks/phase2_bt_main_20261213.json) · [$V_t$](../quality_reports/checks/phase2_vt_main_20261213.json)）已通过验收。按[技术规格](../quality_reports/specs/go_phase2_main_models.md)估计的 $D_t$ 后期扩大 6.68 个百分点，留出校准斜率降至约 0.70。
- 围棋阶段三已在本机完成[重复交手](../Figures/checks/page_phase3_repeat.png)、[固定队列季度追赶](../Figures/checks/page_phase3_catchup.png)和[直接交手](../Figures/checks/page_phase3_headtohead.png)检验。两组出赛率在事前已有显著波动。尚缺相同配对的逐局 BT 留出预测，未重算其他 K 值的历史 Elo。[运行入口](../scripts/analysis/page_phase3.py) · [验收凭据](../quality_reports/checks/go_phase3_20261214_01.json)
- 围棋使用 PAGE 的 2010 至 2021 年窗口。已有[季度全局目损](../tables/page_quarterly_full_game_loss.csv)、[布局与中盘](../tables/page_quarterly_move_loss_distribution_2010_2021.csv)、[官子](../tables/page_quarterly_endgame_loss.csv)及[年度 WHR](../tables/page_annual_whr_distribution_2010_2021.csv)描述结果。[PAGE 复核凭据](../quality_reports/checks/page_20261212.json)
- 围棋 26 个与麻将 26 个全部 52 个原始文件，以及 3,499 个麻将历史派生文件均已迁移至 Google Drive（清单见[原始数据清单](../data/metadata/raw_data_manifest.json) · [麻将派生清单](../data/metadata/mahjong_imported_derived_manifest.json)），本机保留代码、派生面板（含新增[逐局主表](../data/processed/go_pro/page_game_master_2010_2021.csv)与[六阶段决策表](../data/processed/go_pro/page_player_game_decisions_2010_2021.csv)）、图表及凭据，重计算在 [Colab Notebook](../notebooks/colab_runner.ipynb) 运行。2021 年后的围棋对局尚未并入主样本。
- 年度 Elo 分析与两张季度 Elo 单项图已按要求清理。保留逐局数据、季度分析及目损绘图依赖。[云端迁移凭据](../quality_reports/checks/cloud_migration_20261213.json)
- 麻将使用 M.League 和天凤。已核对[赛程与账号覆盖](../explorations/mahjong_sample_frame/frame.json)，天凤派生表仅覆盖四人凤凰桌半庄。[赛程凭据](../quality_reports/checks/mj_frame_20261213_01.json)
- 半庄建表、分半与追赶估计、无 AI 重放已完成[本机合成测试](../quality_reports/checks/mj_pipeline_smoke_20261214_01.json)。待按[Colab 运行说明](../scripts/workflow/MAHJONG_COLAB.md)试跑并核对真实样本损耗。样本门槛和 AI 事件仍为候选设定。
- [天凤役种预测加速版](../notebooks/yaku_predict_fast.ipynb)已完成云端测速并确定使用 **FP16** 跑全库（0.82% 概率差 `>= 1e-4`，最大误差 `< 0.003`）：Colab T4 在 2025 年 1,500 场达 259.9 局/秒，Colab L4 在 2009 年全量（7,186 场）达 503.9 局/秒（单卡折算约 14.5 小时）。已修复天凤 2010 年坏谱隔离与年末核账并通过回归复核（[新凭据](../quality_reports/checks/yaku_fast_20261214_02.json)），待在 Colab L4 跑完 2009 至 2025 年全量。

## 研究决定与独立方案

- [围棋实证设计](../quality_reports/plans/go_ai_shock_design.md)涵盖决策质量、知识传播、受益差异、分布分解、新人学习和竞争结果。可先用本机面板分解改善与人员构成，逐手机制检验需在 Colab 核实实战坐标和候选着估值。[上一版](Archive/design_20261214/quality_reports/plans/go_ai_shock_design.md)
- [麻将实证设计](../quality_reports/plans/mahjong_ai_shock_design.md)初稿涵盖竞争实力、原有玩家追赶、决策质量、分项技能、知识传播和入桌后的学习。

AI 因果识别仍需训练权限和分配资料。[研究记忆](../PROJECT_MEMORY.md)
