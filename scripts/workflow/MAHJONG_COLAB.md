# 麻将三个阶段的 Colab 运行说明

配套[麻将实证设计](../../quality_reports/plans/mahjong_ai_shock_design.md)和[工作流](../../GO_AI_Workflow/README.md)。使用 Python 3.11 或以上，在仓库根目录运行模块。这里采用 CPU 稀疏求解和多进程重放，不需要 GPU。生产估计的计算量很大，优先使用大内存实例，按年安排时段。一次只让一个进程组写同一批次。不要将原始数据库、账号表、抽样名单或逐手输出提交到 Git。

## 准备与试跑

在 Colab 挂载 Drive 并切换到项目根目录。以下是 Bash 命令。可放入一个 `%%bash` 单元，拆开运行时需为每个单元重新定义路径变量。将批次名改为本次唯一编号，恢复计算沿用同一编号。`run.log` 由程序实时同时写入界面和批次根目录，保留退出码。

```bash
set -euo pipefail
ROOT=/content/drive/MyDrive/Projects/GO_AI
test -d "$ROOT/data/raw"
python -m pip install -r scripts/workflow/requirements_mahjong.txt
python -B -m unittest -v scripts.clean.test_mj_panel scripts.ratings.test_mj_strength scripts.decisions.test_mj_replay scripts.workflow.test_mahjong_pipeline
python -B scripts/workflow/verify_raw_manifest.py --verify --raw-dir "$ROOT/data/raw"
PILOT="$ROOT/runs/mj_pilot_01"
python -u -B -m scripts.clean.mahjong_panel --run-dir "$PILOT" --platform tenhou --years 2020 --limit 1000
python -u -B -m scripts.clean.mahjong_panel --run-dir "$PILOT" --platform mleague --years 2020 --limit 12
python -u -B -m scripts.ratings.mahjong_periods --run-dir "$PILOT" --platform tenhou --years 2020 --frequency year --annual-min 2 --splits 4 --pl-splits 2 --simulations 2 --bootstrap 2 --inner-splits 1
python -u -B -m scripts.decisions.mahjong_replay --run-dir "$PILOT" --platform mleague --years 2020 --prefix-every 1
python -u -B -m scripts.decisions.mahjong_replay --run-dir "$PILOT" --platform tenhou --years 2020 --per-player 1 --workers 2 --prefix-every 1
```

`--limit` 取数据库顺序的前若干条，专供接口测试。小样本可能没有可估计的分半网络。先查损耗、手牌核验和断点能否复用，再开新目录跑完整样本。首次部署记录实际依赖版本。`mahjong` 仅用于测试时独立核对向听数。若在现有 Colab 笔记本补充运行入口，按项目要求重排所有单元编号。

## 正式命令

```bash
set -euo pipefail
ROOT=/content/drive/MyDrive/Projects/GO_AI
RUN="$ROOT/runs/mj_main_01"
test -d "$ROOT/data/raw"
python -u -B -m scripts.clean.mahjong_panel --run-dir "$RUN"
python -u -B -m scripts.clean.mahjong_history --run-dir "$RUN"
python -u -B -m scripts.ratings.mahjong_periods --run-dir "$RUN"
python -u -B -m scripts.analysis.mahjong_event --run-dir "$RUN"
python -u -B -m scripts.decisions.mahjong_replay --run-dir "$RUN" --workers 2 --per-player 5 --chunk 128 --prefix-every 100
```

阶段二和阶段三只依赖阶段一的年度主表。`mahjong_history` 单独生成分析六需要的可观测经验，缺少前期历史时只解释所选窗口内的累计场数。原始文件默认读取 `$ROOT/data/raw`，也可显式传 `--raw-dir`。每次处理前将所需库复制到临时 SSD 并核对清单大小及 SHA-256。`--scratch /content` 可指定缓存位置，退出时清除本次临时副本。

- **分期执行。** 年度建表、分半和重放均可追加 `--platform tenhou --years 2018 2019`，联赛用 `--platform mleague` 及开赛年份。天凤完整年度为 2010 至 2024 年，联赛为 2018 至 2025 赛季。追赶模型需包含从 2018 年开始的连续年份和参照期。全期面板完成后运行一次全期追赶模型。分期估计全部完成后可用 `python -u -B -m scripts.ratings.mahjong_periods --run-dir "$RUN" --collect-only` 从验证过的断点重建汇总表。
- **续跑。** 重新执行原命令。年度面板逐年完成，分半、模拟和重抽每 `--batch 10` 次保存，事件模型每 5 次周重抽保存，重放每 `--chunk` 个半庄提交一个分块。程序核查输入、代码、配置、版本和已写文件。参数冲突或损坏时停下复核。不要手动修改完成标志。试跑和正式批次须分离。
- **时间预算。** 正式默认每期最小二乘与整桌排名模型各分半 500 次，三个模拟情景各 100 次，周重抽 200 次，每个模拟或周重抽内部再分半 10 次。可按任务改 `--splits`、`--pl-splits`、`--simulations`、`--bootstrap` 和 `--inner-splits`。事件模型独立设定 `--bootstrap`，默认 100 次。正式运行先用试跑耗时和可用内存估算总量。
- **可比性。** 年度活跃门槛暂用 100 场，天凤季度暂用当季 25 场。事件模型在 2018Q3 至 2019Q2 以不少于 100 场定组。门槛参数分别为 `--annual-min`、`--quarter-min`、`--baseline-min`。联赛常规赛出场即可。初始随机种子为 20261214。门槛、采样量及模拟参数属于可配置的工作设定。

## 交付与核验

相对批次根目录，`<样本>` 分别取 `mahjong_amateur` 和 `mahjong_pro`。下面按数据依赖列出检查点。

| 位置 | 内容及复核 |
|---|---|
| `data/processed/<样本>/hanchan/<年>/` | `panel.parquet` 每场四行，`seat` 按起始东南西北编码 0 至 3。`audit.parquet` 逐场记录互斥去留原因与可重叠警告。检查 `tables/sample_flow_*.csv` 与原赛程差额，特别注意是否覆盖 1,600 场联赛常规赛 |
| `data/processed/<样本>/experience/` | `history.parquet` 以平台、年份、比赛和座位接回面板。首场之前累计数为 0。无法区分先后顺序时标记 `ambiguous_time`，经验箱留空。年度总场数仅作年度描述 |
| `data/interim/<样本>/strength/` | 分期分半及模拟明细。`tables/strength_*.csv` 逐期按 `kind` 列出估计和诊断。`split` 的 `mean_v` 是主估计，保留负值。`bootstrap` 行给出周重抽分位点，分半本身的标准差不等于置信区间 |
| `data/interim/<样本>/incumbents/` | 冻结分组、模型和重抽断点。`tables/logits_*.csv` 给出各组对的相对对数胜算、标准化胜率和百分点变化。`tables/retention_*.csv` 记录留存。未观测状态不能解释为真实退赛 |
| `data/processed/<样本>/replay/<年>/` | `sample/games.parquet` 保存选中牌谱和抽样概率。各块的 `decisions.parquet` 与 `issues.parquet` 分列有效决策和排除原因。`tables/replay_*.csv` 汇总重放、截断和手牌校验数量 |

**赛果口径。** 天凤解析压缩 XML 中的首个 `UN`，按立直供托、`sc`、`owari` 核对结算，持点统一为点，保留原座位。段位或 Rating 缺失以空值和警告标记。缺名、同桌重名或无法核对的终局整场排除。联赛使用首局风位并保留并列名次。线性比较给并列双方各半胜，Plackett-Luce 排除有并列的整场，Logit 排除并列配对。

**分半和模拟。** 按月分层分完整牌桌，在两半各自最大连通分量的共同合格玩家上计算协方差。通过每桌的正规方程求解六个成对比较，避免把所有年度的配对常驻内存。整桌模型使用标准差为 4 的弱正态惩罚，系数除以 4 近似转换到五五开附近的概率尺度。固定个人实力用跨期稳定的身份映射，固定分布以当期合格者的确定分位数校准标准差为 0.05，已知收敛情景让标准差到末期下降 20%。比较 `mean_true_v`、偏误、均方根误差和成功率。周重抽固定当期入选名单，同场副本分到同一半。

**追赶模型。** 用独立基期的座位调整实力分三组。天凤从 2019Q3 逐季跟踪，以 2021Q2 为参照，联赛从 2020 赛季跟踪并以该季为参照。第一套 Logit 使用双方玩家效应之差，第二套使用直接强弱交手的配对固定效应，只取胜负发生过转换的组合。均控制座位，以微弱 L2 惩罚稳定稀疏估计，`--ridge` 默认 0.00001。区间按整周重抽，条件于已定组别。先查基期分半相关、有效重抽数、直接交手支持和极端系数。没有可比分组时不解释事件效应。

**决策与抽样。** 联赛重放全部通过建表的常规赛。天凤在每个账号年内独立无放回抽取最多 5 场，再取所有玩家抽样的并集，四席一同保留。每场入样概率为 $1-\prod_i(1-\min(5/n_i,1))$，调整 `--per-player` 时相应替换 5。估计总体机会频率时按概率倒数加权。账号之间等权的分析另按玩家归一化。

- `opp_efficiency` 采用东场前六巡、未受立直威胁、有不同选择的普通摸牌后舍牌。先比较 `missed_min_shanten`，再于达到最低向听数的可比选择中分析 `loss_u`。后者为同向听最优有效牌枚数减实战有效牌枚数。
- `opp_riichi`、`opp_call`、`opp_push_fold`、`opp_defense`、`opp_endgame` 分别记录可立直、可副露、面临立直的攻守、对所有立直者有现物的防守和南三局起的终局机会。标签可重叠。`unknown` 表示无法判定的副露响应，不能当作放弃。杠牌与和牌更新状态，暂不单独评分。
- M.League 对照打牌后的独立手牌快照。天凤核验实体牌、牌数守恒及可用的和牌手牌。每年抽取约百分之一的入样牌谱，对每局至多前 12 次出牌及响应进行截断重算。`--prefix-every 1` 检查所有入样牌谱。截断不一致会停止，默认任何重放排除都会在汇总后报错。禁止将实战动作、行动后字段、未公开手牌或终局信息用作预测特征。

## 本机回收

Drive 同步后，在本机仓库根目录执行下列 PowerShell 命令。将两个批次名改为实际编号。收集器只复制带匹配 SHA-256 及行数的汇总 CSV 到待审目录，不复制个体牌谱，不覆盖内容不同的文件。

```powershell
python -B -m scripts.workflow.mahjong_collect --run-dir 'G:\My Drive\Projects\GO_AI\runs\mj_main_01' --dest 'explorations/mahjong_review/mj_main_01'
```

正式使用前按工作流另行核对云端退出码、日志、版本、各期样本损耗及估计支持，完成归档及验收。合成测试只验证程序行为，不能替代真实数据验收。
