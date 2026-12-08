"""Kaggle training kernel for one MuleNet wave (vendored MEGA-GNN with MuleNet patches).

Each job in JOBS trains one (model, seed) on its own GPU until max_epoch or the wall-clock stop,
exporting val/test scores at every new best validation epoch. Teammates edit OWNER and JOBS only.
Output: /kaggle/working/runs/<cfg>/<seed>/ per job, plus /kaggle/working/wave/summary.json.
"""
import glob
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

OWNER = "sujanshettigar"
COMMIT = "__COMMIT__"
TARGET_EPOCHS = int("__TARGET_EPOCHS__")
WALL_HOURS = float("__WALL_HOURS__")
JOBS = [("mega_pna", 18, 0), ("multi_pna_eu", 18, 1)]

REPO = "https://github.com/BSujanK/MuleNET.git"
CFGS = {"mega_pna": "configs/mulenet/AML-Small-HI-MEGA-PNA.yaml",
        "multi_pna_eu": "configs/mulenet/AML-Small-HI-Multi-PNA-EU.yaml"}
INPUT_CSV = Path(glob.glob("/kaggle/input/**/HI-Small_Trans.csv", recursive=True)[0])
CACHE = next(iter(glob.glob("/kaggle/input/**/processed_cache", recursive=True)), None)
WORK = Path("/kaggle/working/wave")
RUNS = Path("/kaggle/working/runs")
CLONE = Path("/tmp/mulenet")
SRC = CLONE / "ml" / "megagnn"
VENV = Path("/tmp/venv")
PY = VENV / "bin" / "python"
DATA = Path("/tmp/data")
PYG_WHEELS = "https://data.pyg.org/whl/torch-2.2.0+cu118.html"
os.environ["PYTHONPATH"] = f"{SRC}/genagg"

WORK.mkdir(parents=True, exist_ok=True)
LOG = WORK / "setup.log"
summary = {"owner": OWNER, "target_epochs": TARGET_EPOCHS, "wall_hours": WALL_HOURS, "jobs": JOBS, "steps": {}}


def save_summary():
    (WORK / "summary.json").write_text(json.dumps(summary, indent=2))


def sh(name, cmd, cwd=None):
    start = time.time()
    with LOG.open("a") as log:
        log.write(f"\n===== {name}: {cmd}\n")
        log.flush()
        rc = subprocess.run(["bash", "-lc", cmd], cwd=cwd, stdout=log, stderr=subprocess.STDOUT).returncode
    summary["steps"][name] = {"rc": rc, "seconds": round(time.time() - start, 1)}
    save_summary()
    print(name, summary["steps"][name], flush=True)
    return rc == 0


def capture(cmd):
    return subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True).stdout.strip()


summary["host"] = {"gpus": capture("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"),
                   "cpus": capture("nproc"), "ram": capture("free -g | awk '/Mem/{print $2\" GB\"}'")}
n_gpus = len([g for g in summary["host"]["gpus"].splitlines() if g.strip()])
if n_gpus < len({gpu for _, _, gpu in JOBS}):
    raise SystemExit(f"Need {len({gpu for _, _, gpu in JOBS})} GPUs, found {n_gpus}: set Accelerator to GPU T4 x2")
if subprocess.run(["bash", "-lc", "git ls-remote -q https://github.com >/dev/null"]).returncode:
    raise SystemExit("No internet: turn Internet on in the notebook settings")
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
ok = ok and sh("import", f"{PY} -c 'import torch, MegaGNN; assert torch.cuda.device_count() >= 1'", cwd=SRC)
if not ok:
    raise SystemExit("Environment setup failed: see /kaggle/working/wave/setup.log")

raw = DATA / "AML" / "Small-HI" / "raw"
raw.mkdir(parents=True, exist_ok=True)
if not (raw / INPUT_CSV.name).exists():
    os.symlink(INPUT_CSV, raw / INPUT_CSV.name)
summary["processed_cache"] = CACHE or "none: the first job preprocesses under the dataset lock"
if CACHE:
    shutil.copytree(CACHE, DATA / "AML" / "Small-HI" / "processed", dirs_exist_ok=True)
save_summary()

start = time.time()
procs = []
for model, seed, gpu in JOBS:
    cmd = (f"MULENET_COMMIT={summary['commit']} {PY} -m MegaGNN.main --cfg {CFGS[model]} --gpu {gpu} "
           f"dataset.dir {DATA} out_dir {RUNS} seed {seed} optim.max_epoch {TARGET_EPOCHS} "
           f"train.max_wall_hours {WALL_HOURS}")
    procs.append(((model, seed, gpu), subprocess.Popen(["bash", "-lc", cmd], cwd=SRC,
                                                       stdout=open(WORK / f"{model}_{seed}.log", "w"),
                                                       stderr=subprocess.STDOUT)))
summary["jobs_started"] = time.strftime("%Y-%m-%d %H:%M:%S")
save_summary()
for (model, seed, gpu), proc in procs:
    summary["steps"][f"train_{model}_{seed}"] = {"rc": proc.wait(), "seconds": round(time.time() - start, 1)}
    save_summary()

summary["exports"] = {str(p.relative_to(RUNS)): json.loads(p.read_text())
                      for p in RUNS.rglob("export/run_metrics.json")}
summary["export_mismatch_lines"] = capture(f"grep -rh EXPORT_MISMATCH {WORK} | head -5")
save_summary()
print(json.dumps(summary, indent=2))
