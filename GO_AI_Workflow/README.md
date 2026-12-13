# GO AI 研究工作流

在项目根目录执行脚本，先读[当前状态](CURRENT_STATUS.md)，再打开本次任务的方案和验收凭据。项目采用本地与云端协同的路线二架构：代码、16 MB 派生面板（`data/interim/`、`data/processed/`）、分析表、图形与工作流证据保存在本机并通过 GitHub 同步，约 32 GB 原始数据存放在 Google Drive（`My Drive/Projects/GO_AI/data/raw/`），读取原始棋谱或需要高算力的任务在 Google Colab 执行。脚本统一使用项目相对路径，运行日志进入待审目录并按本规范完成复核与归档。

## 文档分工

| 位置 | 维护内容 |
|---|---|
| [根目录 README](../README.md) | 项目导航 |
| [项目记忆](../PROJECT_MEMORY.md) | 研究动机、长期决定、理由及解释边界。专题论证在 `memos/` |
| 本文 | 长期有效的操作、目录、验收和归档规则 |
| [CURRENT_STATUS](CURRENT_STATUS.md) | 当前已核实的进度、边界、待定事项、决定、独立方案与凭据链接。覆盖过时内容，每次只留一条最近复核摘要 |
| [独立方案](../quality_reports/plans/) | 研究问题、完整识别设计、样本、规格与稳健性方案。注明草案或已确认状态 |
| [技术规格](../quality_reports/specs/) | 字段、版本、参数、输入输出约定和核对标准 |
| [验收凭据](../quality_reports/checks/) | 每批的命令、范围、检查、限制、结果判定、文件哈希和证据路径 |

研究者明确交办的任务直接实施。涉及样本、AI 时间界定或主指标的实质性新选择，先在对话中讨论，确认后把完整决定写入对应的独立方案再实施。探索结果保留探索标签。修订同一方案时更新原文件，历史版本随引用它的批次留存。状态页只链接方案。运行明细归入凭据和日志，避免逐次追加到状态页或另建交接日志。

## 文件位置

以下路径相对项目根目录。`<样本>` 取 `go_pro`、`mahjong_pro` 或 `mahjong_amateur`。本目录下的 `Log` 和 `Archive` 集中保管证据，分析仍使用原有目录。

| 正式路径 | 内容 |
|---|---|
| `data/raw/<样本>/<来源>/` | 围棋 26 个原始文件（约 32 GB）存放在 Google Drive 的 `My Drive/Projects/GO_AI/data/raw/`，本机仅保留 `.gitkeep` 占位，Colab 运行时通过软链接挂载。新版本另存 |
| `data/metadata/` | 来源、取得日期、使用条件、字段字典、覆盖范围、AI 时间线和源文件哈希 |
| `data/interim/<样本>/` | 清洗结果、名单、身份映射和解析记录 |
| `data/processed/<样本>/` | 可复用的评分、棋手时期面板和决策指标。分片、断点和恢复材料置于对应任务的 `temp/<任务>/` |
| `scripts/ingest/`、`scripts/clean/` | 获取、解析和清洗 |
| `scripts/ratings/`、`scripts/decisions/`、`scripts/analysis/` | 评分、局内决策、实证和绘图。工具脚本放在 `scripts/workflow/` |
| `notebooks/` | Colab 云端运行入口（[colab_runner.ipynb](../notebooks/colab_runner.ipynb)） |
| `explorations/<任务>/` | 临时实验和候选输出，按任务隔离 |
| `tables/`、`Figures/checks/`、`Figures/final/` | 正式分析表、诊断图、论文图。沿用稳定文件名 |
| `manuscript/`、`Preambles/` | 论文与附录、共用 LaTeX 设置 |
| `master_supporting_docs/supporting_papers/`、`master_supporting_docs/source_docs/` | 文献、赛事规则和引擎等来源文件 |
| `GO_AI_Workflow/Log/Incoming/<批次>/` | 本批的原始日志和待审 `review.json`。一个批次一个目录 |
| `GO_AI_Workflow/Log/<阶段>/Reviewed/<批次>/` | 原样保存日志、审核说明和 `files/` 下按相对路径保存的脚本、依赖及小型结果副本 |
| `quality_reports/checks/<批次>.json` | 本批唯一的正式验收凭据。新运行使用新编号，同批复验沿用原凭据 |
| `GO_AI_Workflow/Archive/` | 退役脚本、旧方案、旧版正式结果和清理清单。保留原路径、替代版本、原因和哈希 |

### 路线二云端与本地分工

- 26 个原始数据文件（约 32 GB）存放在 Google Drive 的 `My Drive/Projects/GO_AI/data/raw/`，文件哈希与 Drive 标识记录在 [raw_data_manifest.json](../data/metadata/raw_data_manifest.json)。本机工作区保留代码、`data/interim/`、`data/processed/`、分析表、图形与工作流证据。
- 需读取 `data/raw/` 的重计算任务在 Google Colab 通过 [colab_runner.ipynb](../notebooks/colab_runner.ipynb) 执行，运行 [colab_link_data.py](../scripts/workflow/colab_link_data.py) 将云盘原始文件软链接至 `data/raw/` 并把 `.h5` 文件缓存到 Colab 本地 SSD。
- 每次更新 [colab_runner.ipynb](../notebooks/colab_runner.ipynb)（或新增 Colab 笔记本）并同步到 Google Drive 时，必须在每个单元首行标明从 1 开始的连续序号（`[Cell 1]`、`[Cell 2]` 等），新增、删除或重排单元后同步重排全部序号，并在长耗时单元中采用实时行缓冲输出，同步写入 Colab 界面与 `My Drive/Projects/GO_AI/runs/<批次>/run.log`。
- 仓库根目录的 [.gitattributes](../.gitattributes) 启用 `* -text` 规则以保留跨平台原始字节。历史归档复验在 Windows 和 Colab 均使用 `file_review.py verify <阶段> <批次>`，云盘挂载后的实时数据核对使用 [verify_raw_manifest.py](../scripts/workflow/verify_raw_manifest.py) 和 [check_page_tables.py](../scripts/workflow/check_page_tables.py)。

## 运行与协作流程

### 运行分工

- **本机轻量运行**：仅读取 `data/interim/`、`data/processed/` 或 `tables/` 的回归、画图、描述核对、文档整理和归档验收，直接在本机项目根目录执行。
- **Colab 重计算运行**：涉及 `data/raw/`（如逐手 HDF5 或完整赛果）或耗时计算时，先在本机改好代码并推送 GitHub，然后在 Colab 打开 [colab_runner.ipynb](../notebooks/colab_runner.ipynb) 拉取 `main` 分支，运行 [colab_link_data.py](../scripts/workflow/colab_link_data.py) 将 Drive 原始文件软链接进 `data/raw/` 并把所需的 `.h5` 缓存至 Colab 本地 SSD。在 Colab 运行脚本并保存日志与退出码，将生成的表、图、派生面板与日志同步至 `My Drive/Projects/GO_AI/runs/` 或提交回 GitHub，随后按本规范完成 `file_review.py` 归档验收。

### 依赖顺序与执行步骤

围棋数据从 [PAGE 校验清单](../data/metadata/page_sha256.txt)和[原始数据清单](../data/metadata/raw_data_manifest.json)开始核对。重建时先生成[棋手名单](../scripts/analysis/page_player_roster.py)和[逐局记录](../scripts/ratings/page_elo.py)。[年度 WHR](../scripts/analysis/page_annual_whr_distribution.py)直接读取逐局记录。季度分析先生成[活跃面板](../scripts/analysis/page_quarterly_activity.py)，再按任务运行[布局与中盘](../scripts/decisions/page_quarterly_move_loss.py)、[全局](../scripts/analysis/page_full_game_loss.py)或[官子](../scripts/analysis/page_endgame_loss.py)。官子绘图还用到布局与中盘的季度表。局内图复用季度 Elo 绘图模块里的事件日期，保留该依赖即可。

1. 查明本次范围、前置批次和依赖。记录入口、顺序、预计产物、成功条件和已知限制。阶段取 `ingest`、`clean`、`ratings`、`decisions` 或 `analysis`。批次号全项目唯一，用小写英文、数字、下划线和连字符，例如 `page_whr_20261212_01`。
2. 运行前冻结输入、主脚本、辅助脚本、配置和所用方案的 SHA-256。记录解释器、关键包、随机种子及适用的引擎、权重与搜索参数。在 Colab 读取云盘原始大文件前先通过 [verify_raw_manifest.py](../scripts/workflow/verify_raw_manifest.py) 核对哈希。对耗时任务先检查本机或 Colab 运行时的内存、磁盘空间（含本地 SSD 缓存空间）和并发限制，记录已提交进度。每个目标同时只允许一个写入者。复用断点先核对输入、代码、配置和已写分块。
3. 从根目录运行本批所需的完整脚本。将标准输出和错误流写进本批目录，立即记录退出码。已有脚本直接写正式路径时，先保全待替换的旧版及哈希，或在隔离目录复现。新脚本先写临时位置，回读通过后再替换正式文件。失败时保全日志、恢复材料和上次通过验收的版本。
4. 检查终态、脚本版本以及输出能否回读。核对日期、唯一键、重复与缺失、样本量和单位。检查分位数顺序、两段分差之和、图表与底表一致性。围棋需核对黑白方、手数、符号与有效手，麻将需核对同桌标识、名次、结算和决策时可见信息。结果解释注明样本、时段及适用的不确定性。
5. **每批审核结束后，按清单原样归档，回读归档文件复核 SHA-256，随后写入验收凭据并更新 CURRENT_STATUS。** 检查新链接，替换已过时的进度、边界和研究决定。记录局部完成或失败的范围和原因。归档目录表示已经审核，是否成功以凭据判定为准。

## 使用归档工具

从根目录使用 Python 3.11 或更高版本。下面的变量仅示范一批年度 WHR 运行。实际批次换用新编号，按所选入口增减文件。若只需检查当前归档，直接使用本节末尾的 `verify` 命令。

```powershell
$run = 'page_whr_20261212_01'
$pending = "GO_AI_Workflow/Log/Incoming/$run"
New-Item -ItemType Directory -Path $pending
```

在该目录创建 UTF-8 的 `review.json`。运行前先列输入和实际执行的源文件。路径用项目相对路径和正斜杠。

```json
{
  "scope": "复算 PAGE 年度 WHR 分布",
  "command": "python -B scripts/analysis/page_annual_whr_distribution.py",
  "inputs": ["data/processed/go_pro/page_elo_player_game_2010_2021.csv"],
  "sources": ["scripts/analysis/page_annual_whr_distribution.py"]
}
```

确认旧产物已保全后运行。以下命令使用 PowerShell，在失败时也保留日志和退出码。

```powershell
python -B scripts/workflow/file_review.py capture analysis $run
if ($LASTEXITCODE -ne 0) { throw 'Input capture failed' }
python -B scripts/analysis/page_annual_whr_distribution.py *> "$pending/run.log"
$runExitCode = $LASTEXITCODE
Add-Content -LiteralPath "$pending/run.log" -Value "exit_code=$runExitCode"
```

检查实际结果，在同一份 `review.json` 补齐下列字段。首次 `capture` 已将路径数组转成哈希映射，后续操作保留这些映射。参考[已归档的复核说明](Log/analysis/Reviewed/page_20261212/review.json)。

| 字段 | 填写方法 |
|---|---|
| `outputs` | 逐项列出已检查的小型图表或结果路径数组。大型面板保留正式路径和哈希，可用单独的清单作为归档输出。失败且没有结果时填空数组 |
| `logs` | 批次目录内的日志文件名数组，例如 `["run.log"]`。同一目录只放本次列出的日志与审核说明 |
| `exit_code`、`reviewed_on` | 实际退出码和审核日期。缺终态时退出码填 `null` |
| `checks`、`limits` | 实际核对的数值、判定依据、未覆盖范围和失败环节。环境与已使用的参数可放在日志或附加字段中 |
| `decision` | `ACCEPTED` 表示完整执行且实质复核通过，`PARTIAL` 表示仅部分可核实，`FAILED` 表示失败，`SNAPSHOT` 表示既有文件的现状复核 |
| `summary` | 供状态页使用的一行摘要，最多 160 个字符。写清本批核实到哪一步 |

```powershell
python -B scripts/workflow/file_review.py capture analysis $run
if ($LASTEXITCODE -ne 0) { throw 'Output capture failed' }
python -B scripts/workflow/file_review.py file analysis $run
if ($LASTEXITCODE -ne 0) { throw 'Review filing failed' }
python -B scripts/workflow/file_review.py verify analysis $run --live
```

`file` 核对冻结的输入、源文件、输出与日志，复制脚本和小型结果，原样移入 Reviewed，复验后生成凭据，并替换状态页中 `<!-- latest-review -->` 所在的一行。保留这个标记。工具记录审核者给出的判定。执行者负责复核研究内容、更新其余状态段落，并串行办理归档。

历史复验只读归档和凭据。在本机对常规真实文件运行 `--live` 可同时比较当前输入、脚本与产物。由于 `file_review.py` 在 `--live` 模式下会拒绝指向仓库根目录之外（例如 Colab 上的 `/content/drive/...` 或 `/content/local_cache/...`）的软链接，在 Colab 上只运行不带 `--live` 的归档复验，实时数据核对改用 [verify_raw_manifest.py](../scripts/workflow/verify_raw_manifest.py) 和 [check_page_tables.py](../scripts/workflow/check_page_tables.py)。工作副本更新后可能与历史哈希不同。首批复核可直接运行

```powershell
python -B scripts/workflow/file_review.py verify analysis page_20261212
```

## 中断、修订和清理

- 哈希冲突或缺文件时停止验收，先查原始记录和引用关系。已移入 Reviewed 而尚未写出凭据时，可以使用同一编号重试 `file`。凭据已写出而状态写入失败时，先用 `verify` 核对，手动修复状态摘要与链接，保留原凭据。单纯复验使用 `verify`。补做检查或重新执行时另建批次，在新 `review.json` 中用 `previous_receipt` 引用原凭据，保留首次证据和判定。
- 代码修正沿用正式文件名，保留对应已执行版本与辅助脚本。归档只收本批清单中的证据。保留共享 Incoming、未处理批次、原始资料及仍被依赖的断点。大文件引用应指向可取回的实体，哈希只用于核对。
- 清理前列出确切路径、引用方、归档位置和哈希。按研究者授权范围操作，核验保留脚本、链接和结果，在凭据中记录已处理项。历史执行证据不能作为重新启动旧任务的指令。
