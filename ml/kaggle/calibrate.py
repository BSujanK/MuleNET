"""Kaggle calibration and smoke kernel for the MuleNet trainer (vendored MEGA-GNN with MuleNet patches).

Builds the environment, times both models on one and two GPUs, and checks the patches:
export files, label column, F1 self-check, wall-clock stop and resume.
Writes /kaggle/working/calib/summary.json plus logs, exports and the processed dataset cache.
"""
import glob
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

REPO = "https://github.com/BSujanK/MuleNET.git"
COMMIT = os.environ.get("MULENET_COMMIT", "main")
INPUT_CSV = Path(glob.glob("/kaggle/input/**/HI-Small_Trans.csv", recursive=True)[0])
WORK = Path("/kaggle/working/calib")
CLONE = Path("/tmp/mulenet")
SRC = CLONE / "ml" / "megagnn"
VENV = Path("/tmp/venv")
PY = VENV / "bin" / "python"
DATA = Path("/tmp/data")
PYG_WHEELS = "https://data.pyg.org/whl/torch-2.2.0+cu118.html"
os.environ["PYTHONPATH"] = f"{SRC}/genagg"

WORK.mkdir(parents=True, exist_ok=True)
LOG = WORK / "calib.log"
summary = {"steps": {}, "checks": {}}


def save_summary():
    (WORK / "summary.json").write_text(json.dumps(summary, indent=2))


def sh(name, cmd, cwd=None, timeout=None):
    start = time.time()
    with LOG.open("a") as log:
        log.write(f"\n===== {name}: {cmd}\n")
        log.flush()
        try:
            rc = subprocess.run(["bash", "-lc", cmd], cwd=cwd, stdout=log,
                                stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    summary["steps"][name] = {"rc": rc, "seconds": round(time.time() - start, 1)}
    save_summary()
    print(name, summary["steps"][name], flush=True)
    return rc == 0


def capture(cmd):
    return subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True).stdout.strip()


def train_cmd(cfg, out, gpu, iters, epochs=1, extra=""):
    return (f"MULENET_COMMIT={summary.get('commit', 'unknown')} {PY} -m MegaGNN.main --cfg {cfg} --gpu {gpu} "
            f"dataset.dir {DATA} out_dir {out} optim.max_epoch {epochs} train.iter_per_epoch {iters} "
            f"train.eval_period 1 train.ckpt_period 1 {extra}")


def check_exports(tag, root):
    found = {}
    for metrics_path in Path(root).rglob("export/run_metrics.json"):
        metrics = json.loads(metrics_path.read_text())
        scores = metrics_path.parent / "edge_scores.parquet"
        info = capture(f"{PY} -c \"import pandas as p; d=p.read_parquet('{scores}'); "
                       f"print(len(d), sorted(d.columns), d.groupby('split').size().to_dict(), "
                       f"int(d.label.sum()), d.edge_id.is_unique)\"") if scores.exists() else "missing"
        found[str(metrics_path.relative_to(root))] = {"metrics": metrics, "scores": info}
    summary["checks"][tag] = found or "no export found"
    save_summary()


summary["host"] = {
    "gpus": capture("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"),
    "cpus": capture("nproc"),
    "ram": capture("free -g | awk '/Mem/{print $2\" GB\"}'"),
}
save_summary()

ok = sh("clone", f"git clone -q {REPO} {CLONE} && git -C {CLONE} checkout -q {COMMIT}")
summary["commit"] = capture(f"git -C {CLONE} rev-parse --short HEAD")
ok = ok and sh("uv", "pip install -q uv")
ok = ok and sh("venv", f"uv venv {VENV} --python 3.10")
uvpip = f"uv pip install --python {PY}"
ok = ok and sh("torch", f"{uvpip} torch==2.2.2 --index-url https://download.pytorch.org/whl/cu118")
ok = ok and sh("pyg", f"{uvpip} torch_geometric==2.5.3 pyg_lib torch_scatter torch_sparse torch_cluster "
                      f"--find-links {PYG_WHEELS} --index-strategy unsafe-best-match")
ok = ok and sh("deps", f"{uvpip} 'numpy<2' pandas==2.0.3 scikit-learn==1.3.0 scipy datatable yacs munch "
                       "tabulate tqdm wandb tensorboardX torchmetrics networkx matplotlib seaborn ogb pybind11 "
                       "pyyaml setuptools pyarrow gdown")
ok = ok and sh("genagg", f"{uvpip} {SRC}/genagg")
ok = ok and sh("ports_cpp", f"{PY} setup.py build_ext --inplace", cwd=SRC / "MegaGNN" / "cpp")
PIP_NAMES = {"sklearn": "scikit-learn", "yaml": "pyyaml"}
if ok:
    for attempt in range(8):
        r = subprocess.run([str(PY), "-c", "import MegaGNN"], cwd=SRC, capture_output=True, text=True)
        missing = [ln.split("'")[1] for ln in r.stderr.splitlines() if ln.startswith("ModuleNotFoundError")]
        if r.returncode == 0 or not missing:
            break
        mod = missing[0].split(".")[0]
        sh(f"install_{mod}", f"{uvpip} {PIP_NAMES.get(mod, mod)}")
ok = ok and sh("import", f"{PY} -c 'import torch, torch_geometric, MegaGNN; "
                         "print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), "
                         "torch_geometric.__version__)'", cwd=SRC)

raw = DATA / "AML" / "Small-HI" / "raw"
raw.mkdir(parents=True, exist_ok=True)
if not (raw / INPUT_CSV.name).exists():
    os.symlink(INPUT_CSV, raw / INPUT_CSV.name)

MEGA = "configs/mulenet/AML-Small-HI-MEGA-PNA.yaml"
MULTI = "configs/mulenet/AML-Small-HI-Multi-PNA-EU.yaml"
ITERS = 32

if ok:
    ok = sh("mega_32it_incl_preprocess", train_cmd(MEGA, WORK / "mega_a", 0, ITERS), cwd=SRC, timeout=5400)
    check_exports("mega_a", WORK / "mega_a")
    summary["processed_cache_size"] = capture(f"du -sh {DATA}/AML/Small-HI/processed")
    if (DATA / "AML" / "Small-HI" / "processed").exists():
        shutil.copytree(DATA / "AML" / "Small-HI" / "processed", Path("/kaggle/working/processed_cache"),
                        dirs_exist_ok=True)
    save_summary()
if ok:
    sh("multi_32it", train_cmd(MULTI, WORK / "multi_a", 0, ITERS), cwd=SRC, timeout=3600)
    check_exports("multi_a", WORK / "multi_a")
    start = time.time()
    procs = [subprocess.Popen(["bash", "-lc", train_cmd(cfg, WORK / f"conc_{tag}", gpu, ITERS)], cwd=SRC,
                              stdout=open(WORK / f"conc_{tag}.log", "w"), stderr=subprocess.STDOUT)
             for cfg, tag, gpu in [(MEGA, "mega", 0), (MULTI, "multi", 1)]]
    rcs = [p.wait(timeout=3600) for p in procs]
    summary["steps"]["concurrent_mega_gpu0_multi_gpu1"] = {"rc": rcs, "seconds": round(time.time() - start, 1)}
    save_summary()

    sh("resume_stop", train_cmd(MEGA, WORK / "res_a", 0, 8, epochs=3, extra="train.max_wall_hours 0.0001"),
       cwd=SRC, timeout=1800)
    check_exports("res_a", WORK / "res_a")
    prev = [p.parent.parent for p in (WORK / "res_a").rglob("export/run_metrics.json")]
    if prev:
        sh("resume_continue", train_cmd(MEGA, WORK / "res_b", 0, 8, epochs=3,
                                         extra=f"train.resume_from {prev[0]}"), cwd=SRC, timeout=1800)
        check_exports("res_b", WORK / "res_b")

summary["export_mismatch_lines"] = capture(f"grep -rh EXPORT_MISMATCH {WORK} | head -5")
save_summary()
print(json.dumps(summary, indent=2))
