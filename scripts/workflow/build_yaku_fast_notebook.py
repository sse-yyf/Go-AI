"""Build a standalone Colab entry point from the reviewed local scripts and hashes."""
from base64 import b64encode, b64decode
import argparse
import hashlib
import io
import json
from pathlib import Path
import textwrap
import zipfile

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "notebooks/yaku_predict_fast.ipynb"


def payload():
    index = json.loads((ROOT / "data/metadata/raw_data_manifest.json").read_text(encoding="utf-8"))
    data = {}
    for year in range(2009, 2026):
        rel = f"data/raw/mahjong_amateur/tenhou/source_databases/tenhou-original-xml/{year}.db"
        data[str(year)] = {k: index["files"][rel][k] for k in ("size_bytes", "sha256")}
    files = {"tenhou_sha256.json": json.dumps(data, sort_keys=True).encode()}
    for tag in ("engine", "encoder", "model", "norm", "run", "job"):
        name = f"yaku_fast_{tag}.py"
        files[name] = (ROOT / "scripts/decisions" / name).read_bytes()
    files["verify_raw_manifest.py"] = (ROOT / "scripts/workflow/verify_raw_manifest.py").read_bytes()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for name, content in sorted(files.items()):
            if name.endswith(".py"):
                compile(content, name, "exec")
            item = zipfile.ZipInfo(name)
            item.create_system = 3
            archive.writestr(item, content, compress_type=zipfile.ZIP_DEFLATED)
    encoded = b64encode(buf.getvalue()).decode()
    with zipfile.ZipFile(io.BytesIO(b64decode(encoded))) as archive:
        for name, content in files.items():
            if archive.read(name) != content:
                raise ValueError(f"Payload mismatch in {name}")
    return hashlib.sha256(buf.getvalue()).hexdigest(), encoded


def build(archive_path=None, runtime=None):
    sha, code = payload()
    manifest = json.loads((ROOT / "data/metadata/mahjong_yaku_v22_manifest.json").read_text(encoding="utf-8"))
    release = manifest["files"]["yaku_colab.zip"]["sha256"]
    cells = []

    def cell(title, content, markdown=False, folded=False):
        n = len(cells) + 1
        uid = f"yaku-fast-{n}"
        source = f"# [Cell {n}] {title}\n" + textwrap.dedent(content).strip() + "\n"
        entry = dict(cell_type="markdown" if markdown else "code", id=uid, metadata={"id": uid},
                     source=source.splitlines(keepends=True))
        if not markdown:
            compile(source, uid, "exec")
            entry.update(outputs=[], execution_count=None)
        if folded:
            entry["metadata"]["cellView"] = "form"
        cells.append(entry)

    cell("天凤役种预测加速版", """
    使用 GPU 运行时。只需上传此笔记本，模型、试跑样本与年度数据库沿用 Drive 中的原文件。默认只跑 68 场核对和重复样本测速，不会启动年度任务。

    每种精度都核对 37,400 行的 11 列元数据与 44 个役种概率。混合精度用 FP16 做主要矩阵运算，保留 FP32 残差和输出。它会改变部分预测值。全样本试跑要求最大绝对误差小于 0.003，平均绝对误差小于 0.00002。要沿用原版的最大误差要求 0.0001，请选 **fp32**。两种精度分目录存储。

    从头运行后查看第 5 格的速度和误差。目标为每秒至少 304.71 局，约每秒 1.58 万行。全库的实际行数取决于对局长度。
    """, markdown=True)

    cell("设置任务和精度", """
    MODE = "pilot"       # pilot 核对和测速，annual 年度计算，verify 合并复核
    PRECISION = "both"   # 试跑同时测试两种精度。年度任务明确选择 fp16 或 fp32
    YEARS = [2025]       # 全库改为 list(range(2009, 2026))
    NEW_BLOCKS = 3       # 每年新跑的分片数。每片 500 场，0 表示该年全部剩余分片
    BATCH_SIZE = 128
    CHUNK_GAMES = 16
    WORKERS = 2          # CPU 编码进程数
    CUDA_GRAPHS = True
    SHARDS = 1           # 独立 GPU 运行时总数，单机保持 1
    SHARD = 0            # 当前运行时的编号，从 0 开始
    assert MODE in ("pilot", "annual", "verify")
    assert PRECISION in (("fp16", "fp32", "both") if MODE == "pilot" else ("fp16", "fp32"))
    assert YEARS and len(YEARS) == len(set(YEARS)) and all(2009 <= y <= 2025 for y in YEARS)
    assert 0 <= SHARD < SHARDS and NEW_BLOCKS >= 0
    assert MODE != "verify" or SHARDS == 1
    """)

    cell("挂载 Drive 并检查运行环境", r"""
    import base64, hashlib, importlib.util, io, json, os, shutil, subprocess, sys, tempfile, uuid, zipfile
    from pathlib import Path
    from google.colab import drive
    import torch

    if MODE != "verify" and not torch.cuda.is_available():
        raise RuntimeError("请先选择 GPU 运行时")
    drive.mount("/content/drive")
    ROOT = Path("/content/drive/MyDrive/Projects/GO_AI")
    SOURCE = ROOT / "models/mahjong_yaku_v22/yaku_colab.zip"
    RAW = ROOT / "data/raw/mahjong_amateur/tenhou/source_databases/tenhou-original-xml"
    WORK = Path("/content/yaku_fast_v22")
    WORK.mkdir(exist_ok=True)
    OUTPUT = ROOT / "runs/mahjong_yaku_v22_fast"
    BATCH = ROOT / "runs" / ("yaku_fast_" + MODE + "_" + uuid.uuid4().hex[:12])
    BATCH.mkdir(parents=True)
    LOG = BATCH / "run.log"
    REPORT = BATCH / "benchmark.json"
    def log(*parts):
        line = " ".join(map(str, parts))
        print(line, flush=True)
        with LOG.open("a", encoding="utf-8", buffering=1) as stream:
            print(line, file=stream, flush=True)
    log("GPU", torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU")
    log("CPU", os.cpu_count(), "Local SSD free GB", round(shutil.disk_usage(WORK).free / 1e9, 2))
    log("Memory", Path("/proc/meminfo").read_text().splitlines()[:3])
    log("Run log", LOG, "Output", OUTPUT)
    if importlib.util.find_spec("pyarrow") is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pyarrow"])
    release = SOURCE.read_bytes()
    if hashlib.sha256(release).hexdigest() != "__ZIP__":
        raise ValueError("模型包 SHA-256 不匹配")
    with zipfile.ZipFile(io.BytesIO(release)) as archive:
        archive.extractall(WORK)
    log("Verified frozen package", hashlib.sha256(release).hexdigest())
    """.replace("__ZIP__", release))

    cell("解包随附的加速脚本并校验哈希", r'''
    #@title 解包加速脚本
    payload = base64.b64decode("""__CODE__""")
    if hashlib.sha256(payload).hexdigest() != "__SHA__":
        raise ValueError("加速包 SHA-256 不匹配")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        archive.extractall(WORK / "colab")
    log("Verified accelerator", hashlib.sha256(payload).hexdigest())
    '''.replace("__SHA__", sha).replace("__CODE__", code), folded=True)

    cell("执行、核对误差并估算全库耗时", r"""
    from collections import deque
    import time

    MAX_DRIVE_RETRIES = 10
    TRANSIENT_ERRORS = (
        "FileNotFoundError",
        "OSError",
        "IOError",
        "Transport endpoint",
        "Input/output error",
        "TimeoutError",
        "Stale file handle",
    )
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1", TMPDIR="/content")
    env.pop("YAKU_BUNDLE", None)

    def safe_write_log(text):
        try:
            with LOG.open("a", encoding="utf-8", buffering=1) as stream:
                stream.write(text)
        except OSError:
            pass

    remaining_years = list(YEARS)
    active_year = None
    for attempt in range(1, MAX_DRIVE_RETRIES + 2):
        command = [sys.executable, "-u", "-B", str(WORK / "colab/yaku_fast_job.py"),
                   "--out", str(OUTPUT), "--report", str(REPORT), "--mode", MODE,
                   "--raw", str(RAW), "--precision", PRECISION, "--batch-size", str(BATCH_SIZE),
                   "--workers", str(WORKERS), "--chunk-games", str(CHUNK_GAMES),
                   "--shards", str(SHARDS), "--shard", str(SHARD), "--blocks", str(NEW_BLOCKS),
                   "--stress-parts", "1" if MODE == "pilot" else "0", "--years", *map(str, remaining_years)]
        if not CUDA_GRAPHS:
            command.append("--no-graphs")
        print(f"=== Attempt {attempt}/{MAX_DRIVE_RETRIES + 1}: years={remaining_years} ===", flush=True)
        print(*command, flush=True)
        safe_write_log(f"\n=== Attempt {attempt}/{MAX_DRIVE_RETRIES + 1}: years={remaining_years} ===\n")
        safe_write_log(" ".join(command) + "\n")
        tail = deque(maxlen=40)
        with subprocess.Popen(command, cwd=WORK, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, bufsize=1, env=env) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                tail.append(line)
                safe_write_log(line)
                if line.startswith("Caching and checking SHA-256 ") and line.strip().endswith(".db"):
                    stem = line.strip().rsplit(" ", 1)[-1][:-3]
                    if stem.isdigit():
                        active_year = int(stem)
            rc = process.wait()
        safe_write_log("exit_code=" + str(rc) + "\n")
        print("exit_code=" + str(rc), flush=True)
        if rc == 0:
            break
        tail_text = "".join(tail)
        is_transient = any(tok in tail_text for tok in TRANSIENT_ERRORS) or not OUTPUT.is_dir()
        if MODE != "annual" or attempt > MAX_DRIVE_RETRIES or not is_transient:
            raise RuntimeError("运行失败，请查看 " + str(LOG))
        if active_year is not None:
            remaining_years = [y for y in remaining_years if y >= active_year]
        wait_s = min(30 * attempt, 120)
        print(f"检测到 Drive 挂载瞬断或读写异常，等待 {wait_s}s 后恢复并重试（从 {remaining_years[0]} 年续跑）...", flush=True)
        time.sleep(wait_s)
        for _ in range(12):
            if Path("/content/drive/MyDrive").is_dir() and RAW.is_dir() and OUTPUT.is_dir():
                break
            if not Path("/content/drive/MyDrive").is_dir():
                try:
                    drive.mount("/content/drive", force_remount=True)
                except Exception:
                    pass
            time.sleep(5)
        if not (RAW.is_dir() and OUTPUT.is_dir()):
            raise RuntimeError("Google Drive 挂载未能恢复，请手动重新连接后继续")

    info = json.loads(REPORT.read_text())
    def show_rate(label, rate):
        hours = rate["projected_hours_by_round"]
        log(label, f'{rate["rows_per_second"]:,.0f} 行/秒，{rate["rounds_per_second"]:.1f} 局/秒。',
            f'按总局数折算单卡约 {hours:.1f} 小时。理想并行至少 {rate["ideal_parallel_workers_24h"]} 张同速卡。')
    for precision, test in info["tests"].items():
        err = test["errors"]
        log(precision, f'最大绝对误差 {err["max_abs"]:.7f}，平均 {err["mean_abs"]:.8f}。',
            f'{err["above_1e_4"]:,} 个概率的误差达到或超过 0.0001。')
        if "warm_repeated_pilot" in test:
            show_rate("重复试跑样本，写入本地 SSD", test["warm_repeated_pilot"])
    for row in info.get("annual", []):
        if "rate" in row:
            show_rate(str(row["year"]) + " 新分片，含 Drive 写入与回读", row["rate"])
    log("报告", REPORT)
    """)

    cell("年度测速与续跑", """
    1. 先将第 2 格改成 `MODE = "annual"`，明确选择 `PRECISION = "fp16"` 或 `"fp32"`。保留 2025 年 3 个分片，从第 2 格重新执行。年度任务会先重做全试跑误差检查。以真实分片速度判断能否达到 24 小时。估算未计年度库首次复制、断线、重启和最终复核。
    2. 全量时把 YEARS 设成 2009 至 2025 年，NEW_BLOCKS 改为 0。预计结果约 215 GB，先检查 Drive 空间。每 500 场核验 SHA-256 并记录断点。复用时核对输入、权重、脚本、批量参数和分片内容。每份结果仅保留一个写入者。
    3. 如果已有多个可用 GPU 运行时，设置相同的 SHARDS，每个运行时选择不同的 SHARD。所有任务结束后，用单个运行时将 MODE 改成 verify，SHARDS 设成 1，SHARD 设成 0，重跑第 2 至 5 格，检查所有分片和年度覆盖。
    4. 结果在 My Drive/Projects/GO_AI/runs/mahjong_yaku_v22_fast 下，原版目录保持不变。年度分片与试跑输出分开。每次运行的日志和报告路径见第 3 格。
    """, markdown=True)

    notebook = dict(nbformat=4, nbformat_minor=5, cells=cells,
                    metadata={"accelerator": "GPU", "colab": {"name": TARGET.name},
                              "kernelspec": {"display_name": "Python 3", "name": "python3"}})
    temp = TARGET.with_suffix(".ipynb.tmp")
    temp.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if json.loads(temp.read_text(encoding="utf-8")) != notebook:
        raise ValueError("Notebook serialization failed")
    temp.replace(TARGET)
    print(f"{TARGET.name} embeds {sha}, {len(cells)} cells, all code cells compiled")
    if archive_path is not None:
        import nbformat
        nbformat.validate(nbformat.read(TARGET, as_version=4))
        if hashlib.sha256(archive_path.read_bytes()).hexdigest() != release:
            raise ValueError("Wrong pilot archive")
        runtime.mkdir(parents=True, exist_ok=False)
        with zipfile.ZipFile(archive_path) as archive:
            archive.extractall(runtime)
        blob = "".join(notebook["cells"][3]["source"]).split('b64decode("""')[1].split('"""')[0]
        if hashlib.sha256(b64decode(blob)).hexdigest() != sha:
            raise ValueError("Notebook payload SHA-256 mismatch")
        with zipfile.ZipFile(io.BytesIO(b64decode(blob))) as archive:
            archive.extractall(runtime / "colab")
        print("Validated notebook and extracted both packages", release, sha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Local copy of yaku_colab.zip for smoke tests")
    parser.add_argument("--runtime", type=Path, help="New empty test runtime to stage")
    args = parser.parse_args()
    if (args.archive is None) != (args.runtime is None):
        parser.error("Provide both --archive and --runtime for a local test")
    build(args.archive, args.runtime)
