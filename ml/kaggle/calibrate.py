"""Kaggle calibration kernel: build the MEGA-GNN environment on a T4 x2 session and time both models.

Writes /kaggle/working/calib/summary.json plus every run's logs and stats.
"""
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

MEGA_REPO = "https://github.com/hcagri/MEGA-GNN-TMLR.git"
INPUT_CSV = Path("/kaggle/input/ibm-transactions-for-anti-money-laundering-aml/HI-Small_Trans.csv")
WORK = Path("/kaggle/working/calib")
SRC = Path("/tmp/mega")
VENV = Path("/tmp/venv")
PY = VENV / "bin" / "python"
DATA = Path("/tmp/data")
PYG_WHEELS = "https://data.pyg.org/whl/torch-2.2.0+cu118.html"
os.environ["PYTHONPATH"] = f"{SRC}/genagg"

WORK.mkdir(parents=True, exist_ok=True)
LOG = WORK / "calib.log"
summary = {"steps": {}}


def save_summary():
    (WORK / "summary.json").write_text(json.dumps(summary, indent=2))


def sh(name, cmd, cwd=None, env=None, timeout=None):
    start = time.time()
    with LOG.open("a") as log:
        log.write(f"\n===== {name}: {cmd}\n")
        log.flush()
        try:
            rc = subprocess.run(["bash", "-lc", cmd], cwd=cwd, env=env, stdout=log,
                                stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    summary["steps"][name] = {"rc": rc, "seconds": round(time.time() - start, 1)}
    save_summary()
    print(name, summary["steps"][name], flush=True)
    return rc == 0


def capture(cmd):
    return subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True).stdout.strip()


def train_cmd(cfg, out, gpu, iters, epochs=1):
    return (f"{PY} -m MegaGNN.main --cfg {cfg} --gpu {gpu} "
            f"dataset.dir {DATA} out_dir {out} wandb.use False "
            f"optim.max_epoch {epochs} train.iter_per_epoch {iters} train.eval_period 1 "
            f"train.ckpt_period 1 train.enable_ckpt True")


summary["host"] = {
    "gpus": capture("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader"),
    "cpus": capture("nproc"),
    "ram": capture("free -g | awk '/Mem/{print $2\" GB\"}'"),
    "system_python": capture("python --version"),
}
save_summary()

ok = sh("clone", f"git clone --depth 1 {MEGA_REPO} {SRC}")
summary["mega_commit"] = capture(f"git -C {SRC} rev-parse HEAD")
ok = ok and sh("uv", "pip install -q uv")
ok = ok and sh("venv", f"uv venv {VENV} --python 3.10")
uvpip = f"uv pip install --python {PY}"
ok = ok and sh("torch", f"{uvpip} torch==2.2.2 --index-url https://download.pytorch.org/whl/cu118")
ok = ok and sh("pyg", f"{uvpip} torch_geometric==2.5.3 pyg_lib torch_scatter torch_sparse torch_cluster "
                      f"--find-links {PYG_WHEELS} --index-strategy unsafe-best-match")
ok = ok and sh("deps", f"{uvpip} 'numpy<2' pandas==2.0.3 scikit-learn==1.3.0 scipy datatable yacs munch "
                       "tabulate tqdm wandb tensorboardX torchmetrics networkx matplotlib seaborn ogb pybind11 "
                       "pyyaml setuptools pyarrow")
ok = ok and sh("genagg", f"{uvpip} {SRC}/genagg")
ok = ok and sh("ports_cpp", f"{PY} setup.py build_ext --inplace", cwd=SRC / "MegaGNN" / "cpp")
ok = ok and sh("import", f"{PY} -c 'import torch, torch_geometric, MegaGNN; "
                         "print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), "
                         "torch_geometric.__version__)'", cwd=SRC)
summary["env"] = capture(f"{PY} -c 'import torch, torch_geometric; print(torch.__version__, "
                         f"torch.version.cuda, torch_geometric.__version__)'")

raw = DATA / "AML" / "Small-HI" / "raw"
raw.mkdir(parents=True, exist_ok=True)
if not (raw / INPUT_CSV.name).exists():
    os.symlink(INPUT_CSV, raw / INPUT_CSV.name)

MEGA = "configs/PNA/AML-Small-HI-MEGA-PNA.yaml"
MULTI = "configs/PNA/AML-Small-HI-Multi-PNA.yaml"
ITERS = 32

if ok:
    ok = sh("mega_32it_incl_preprocess", train_cmd(MEGA, WORK / "mega_a", 0, ITERS), cwd=SRC, timeout=5400)
if ok:
    sh("mega_32it", train_cmd(MEGA, WORK / "mega_b", 0, ITERS), cwd=SRC, timeout=3600)
    sh("multi_32it", train_cmd(MULTI, WORK / "multi_a", 0, ITERS), cwd=SRC, timeout=3600)
    start = time.time()
    procs = [subprocess.Popen(["bash", "-lc", train_cmd(cfg, WORK / f"conc_{tag}", gpu, ITERS)], cwd=SRC,
                              stdout=open(WORK / f"conc_{tag}.log", "w"), stderr=subprocess.STDOUT)
             for cfg, tag, gpu in [(MEGA, "mega", 0), (MULTI, "multi", 1)]]
    rcs = [p.wait(timeout=3600) for p in procs]
    summary["steps"]["concurrent_mega_gpu0_multi_gpu1"] = {"rc": rcs, "seconds": round(time.time() - start, 1)}

processed = capture(f"du -sh {DATA}/AML/Small-HI/processed 2>/dev/null")
summary["processed_cache_size"] = processed
for stats in WORK.rglob("stats.json"):
    rel = stats.relative_to(WORK)
    summary.setdefault("stats_files", []).append(str(rel))
save_summary()
if (DATA / "AML" / "Small-HI" / "processed").exists():
    shutil.copytree(DATA / "AML" / "Small-HI" / "processed", WORK / "processed_cache", dirs_exist_ok=True)
print(json.dumps(summary, indent=2))
