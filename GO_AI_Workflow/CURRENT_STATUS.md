# GO AI 当前状态

## 最近一次复核

<!-- latest-review --> 2026-12-17 · ACCEPTED · 修复 M.League 自摸 t 前缀、暗杠 _XX_ 与终局供托校验，通过 32 项单元测试及 2020 赛季 12 场真机试跑。 [验收凭据](../quality_reports/checks/mj_pipeline_fix_20261217_01.json)

## 当前进度与边界

- 围棋阶段一（[1A](../quality_reports/checks/phase1_audit_20261213.json) · [1B](../quality_reports/checks/phase1_bt_sim_20261213.json)）与阶段二（[$D_t$](../quality_reports/checks/phase2_bt_main_20261213.json) · [$V_t$](../quality_reports/checks/phase2_vt_main_20261213.json)）已通过验收。按[技术规格](../quality_reports/specs/go_phase2_main_models.md)估计的 $D_t$ 后期扩大 6.68 个百分点，留出校准斜率降至约 0.70。
- 围棋阶段三已在本机完成[重复交手](../Figures/checks/page_phase3_repeat.png)、[固定队列季度追赶](../Figures/checks/page_phase3_catchup.png)和[直接交手](../Figures/checks/page_phase3_headtohead.png)检验。两组出赛率在事前已有显著波动。尚缺相同配对的逐局 BT 留出预测，未重算其他 K 值的历史 Elo。[运行入口](../scripts/analysis/page_phase3.py) · [验收凭据](../quality_reports/checks/go_phase3_20261214_01.json)
- 围棋使用 PAGE 的 2010 至 2021 年窗口。已有[季度全局目损](../tables/page_quarterly_full_game_loss.csv)、[布局与中盘](../tables/page_quarterly_move_loss_distribution_2010_2021.csv)、[官子](../tables/page_quarterly_endgame_loss.csv)及[年度 WHR](../tables/page_annual_whr_distribution_2010_2021.csv)描述结果。[PAGE 复核凭据](../quality_reports/checks/page_20261212.json)
- 围棋 26 个与麻将 26 个全部 52 个原始文件，以及 3,499 个麻将历史派生文件均已迁移至 Google Drive（清单见[原始数据清单](../data/metadata/raw_data_manifest.json) · [麻将派生清单](../data/metadata/mahjong_imported_derived_manifest.json)），本机保留代码、派生面板（含新增[逐局主表](../data/processed/go_pro/page_game_master_2010_2021.csv)与[六阶段决策表](../data/processed/go_pro/page_player_game_decisions_2010_2021.csv)）、图表及凭据，重计算在 [Colab Notebook](../notebooks/colab_runner.ipynb) 运行。2021 年后的围棋对局尚未并入主样本。
- 年度 Elo 分析与两张季度 Elo 单项图已按要求清理。保留逐局数据、季度分析及目损绘图依赖。[云端迁移凭据](../quality_reports/checks/cloud_migration_20261213.json)
- 麻将使用 M.League 和天凤。已核对[赛程与账号覆盖](../explorations/mahjong_sample_frame/frame.json)，天凤派生表仅覆盖四人凤凰桌半庄。[赛程凭据](../quality_reports/checks/mj_frame_20261213_01.json)
- 半庄建表、分半与追赶估计、无 AI 重放已完成[本机合成测试](../quality_reports/checks/mj_pipeline_smoke_20261214_01.json)及 [M.League 真实数据兼容修复与 2020 真机试跑](../quality_reports/checks/mj_pipeline_fix_20261217_01.json)（修复自摸 `t` 前缀、暗杠 `_XX_` 记法及终局供托校验，2018 至 2025 常规赛全部 1,600 场面板通过、2020 前 12 场重放 0 问题）。待在 [麻将阶段一至三 Notebook](../notebooks/mahjong_runner.ipynb) 续跑 `mj_pilot_02` 并按[Colab 运行说明](../scripts/workflow/MAHJONG_COLAB.md)启动 `mj_main_01`（大内存 CPU）。样本门槛和 AI 事件仍为候选设定。
- [天凤役种预测加速版](../notebooks/yaku_predict_fast.ipynb)已完成 2009 至 2025 年 FP16 全库推理并验收（4,938 个分片、2,465,343 场有效半庄、1,371,610,737 行、218.62 GB 存云端，另精确记录 13 场 XML 异常与 3 场双编码器确认坏重放，最大原生误差 0.001272）。[年度汇总表](../tables/tenhou_yaku_v22_fp16_summary_2009_2025.csv) · [全库清单](../data/metadata/tenhou_yaku_v22_fp16_manifest.json) · [验收凭据](../quality_reports/checks/yaku_fast_full_20261217.json)

## 研究决定与独立方案

- [围棋实证设计](../quality_reports/plans/go_ai_shock_design.md)涵盖决策质量、知识传播、受益差异、分布分解、新人学习和竞争结果。可先用本机面板分解改善与人员构成，逐手机制检验需在 Colab 核实实战坐标和候选着估值。[上一版](Archive/design_20261214/quality_reports/plans/go_ai_shock_design.md)
- [麻将实证设计](../quality_reports/plans/mahjong_ai_shock_design.md)初稿涵盖竞争实力、原有玩家追赶、决策质量、分项技能、知识传播和入桌后的学习。

AI 因果识别仍需训练权限和分配资料。[研究记忆](../PROJECT_MEMORY.md)
