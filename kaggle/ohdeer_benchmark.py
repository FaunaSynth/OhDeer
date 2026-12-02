# %% [markdown]
# # ohdeer · clean install + standard speed benchmark
#
# What a judge would do: install `ohdeer` from its source on a fresh machine, run
# its tests, then time it on competition photos.
#
# | Run | Photos | Device |
# |---|---|---|
# | raw photos, ensemble (default) | 1,000 | GPU |
# | raw photos, `--fast` (one classifier) | 1,000 | GPU |
# | given boxes (`--boxes`, the competition CSV), ensemble | 1,000 | GPU |
# | raw photos, ensemble | 100 | CPU only |
# | raw photos, `--fast` | 100 | CPU only |
#
# Times include starting the tool and loading the models, as a user would see them.
#
# ## Setup on Kaggle
# 1. **Add data:** competition `snapshot-wi-oh-deer`; your dataset `ohdeer-tool` (the folder
#    `kaggle/ohdeer-tool/`: source, tests, and `weights/`). If the upload flattened the
#    folders, the notebook rebuilds the layout from the file names.
# 2. **Settings:** Accelerator **GPU T4 x2** (one is used); **Internet on** (pip installs
#    `onnxruntime-gpu` and `pytest`).
# 3. **Save Version → Save & Run All** (~15–25 min).

# %%
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ON_KAGGLE = Path("/kaggle/input").exists()
N_GPU, N_CPU = (1000, 100) if ON_KAGGLE else (10, 3)
if ON_KAGGLE:
    INPUT, WORK = Path("/kaggle/input"), Path("/kaggle/working")
    TOOL = next(INPUT.rglob("pyproject.toml")).parent  # the dataset folder (nested or flattened)
    PHOTO_DIR = next(INPUT.rglob("SSWI*.jpg")).parent
    DATA_CSV = next(INPUT.rglob("Snapshot_WI-Oh_Deer_data-v2.csv"))
else:
    ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "kaggle" / "ohdeer-tool").exists())
    INPUT, WORK = ROOT, ROOT / "outputs" / "kaggle_local"
    TOOL = ROOT / "kaggle" / "ohdeer-tool"
    PHOTO_DIR = ROOT / "data" / "raw" / "Snapshot_WI-Oh_Deer_Photos" / "Deer"
    DATA_CSV = ROOT / "data" / "raw" / "Snapshot_WI-Oh_Deer_data-v2.csv"
OUT = WORK / "benchmark"
OUT.mkdir(parents=True, exist_ok=True)
OHDEER = f'"{sys.executable}" -m ohdeer.cli'  # same as the `ohdeer` command, on any PATH


def sh(command, **kwargs):
    print("$", command)
    result = subprocess.run(command, shell=True, capture_output=True, text=True, **kwargs)
    print((result.stdout + result.stderr)[-3000:])
    return result

# %%
# ---- 1. Clean install from source (the input is read-only, so install from a copy) -------
def place(path):
    """Where a dataset file belongs in the source tree, by its name (so a flattened upload works too)."""
    name = path.name
    if name in ("pyproject.toml", "README.md", "LICENSE"):
        return name
    if name == "conftest.py" or name.startswith("test_"):
        return f"tests/{name}"
    if path.suffix in (".pt", ".onnx"):
        return f"weights/{name}"
    if path.suffix == ".py" or name == "config.json":
        return f"ohdeer/{name}"
    return None


if ON_KAGGLE:
    SRC = WORK / "ohdeer_src"
    if SRC.exists():
        shutil.rmtree(SRC)
    files = [p for p in TOOL.rglob("*") if p.is_file() and ".pytest_cache" not in p.parts]
    print("dataset files:", *sorted(str(p.relative_to(TOOL)) for p in files), sep="\n  ")
    for p in sorted(files, key=lambda p: len(p.parts), reverse=True):  # shallowest copy of a name wins
        if place(p):
            (SRC / place(p)).parent.mkdir(parents=True, exist_ok=True)
            (SRC / place(p)).unlink(missing_ok=True)
            os.symlink(p, SRC / place(p)) if p.suffix in (".pt", ".onnx") else shutil.copy(p, SRC / place(p))
    print("rebuilt source tree:", *sorted(str(p.relative_to(SRC)) for p in SRC.rglob("*") if p.is_file()),
          sep="\n  ")
    start = time.perf_counter()
    install = sh(f'{sys.executable} -m pip install "{SRC}[gpu,dev]"')
    install_seconds = time.perf_counter() - start
    if install.returncode != 0:
        raise SystemExit("Clean install FAILED: see pip's output above.")
else:
    SRC, install, install_seconds = TOOL, None, 0.0
sh(f"{OHDEER} --version")
tests = sh(f"cd {SRC} && {sys.executable} -m pytest -q")

# %%
# ---- 2. Environment ------------------------------------------------------------------------
import torch  # noqa: E402

gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
env = {"gpu": gpu, "cpu_cores": os.cpu_count(), "torch": torch.__version__,
       "torch_cuda": torch.version.cuda, "python": sys.version.split()[0]}
try:
    import onnxruntime as ort
    env.update(onnxruntime=ort.__version__, ort_providers=ort.get_available_providers())
except ImportError:
    env["onnxruntime"] = "missing"
print(json.dumps(env, indent=2))
os.environ["OHDEER_WEIGHTS_DIR"] = str(SRC / "weights")
sh(f"{OHDEER} weights")

# %%
# ---- 3. Timed runs -------------------------------------------------------------------------
photos = sorted(PHOTO_DIR.glob("SSWI*.jpg"))


def subset(n):
    folder = WORK / f"photos_{n}"
    if not folder.exists():
        folder.mkdir()
        for p in photos[:n]:
            os.symlink(p, folder / p.name) if ON_KAGGLE else shutil.copy(p, folder / p.name)
    return folder


runs = [("raw photos, ensemble", N_GPU, "cuda", ""), ("raw photos, --fast", N_GPU, "cuda", "--fast"),
        ("given boxes, ensemble", N_GPU, "cuda", f'--boxes "{DATA_CSV}"'),
        ("raw photos, ensemble", N_CPU, "cpu", ""), ("raw photos, --fast", N_CPU, "cpu", "--fast")]
rows = []
for name, n, device, options in runs:
    if device == "cuda" and not torch.cuda.is_available():
        continue
    out = OUT / f"{device}_{name.split(',')[0].replace(' ', '_')}_{'fast' if 'fast' in options else 'ens'}.csv"
    start = time.perf_counter()
    result = sh(f'{OHDEER} predict "{subset(n)}" --out "{out}" --device {device} {options}')
    seconds = time.perf_counter() - start
    ok = result.returncode == 0
    rows.append({"run": name, "device": gpu if device == "cuda" else f"CPU ({os.cpu_count()} cores)", "photos": n,
                 "seconds": round(seconds, 1), "photos_per_s": round(n / seconds, 2) if ok else "failed"})
    print(rows[-1])

# %%
# ---- 4. Report -------------------------------------------------------------------------------
lines = ["# ohdeer benchmark", "", f"Environment: `{json.dumps(env)}`", "",
         f"Clean install from source: {'ok' if install is None or install.returncode == 0 else 'FAILED'} "
         f"({install_seconds:.0f} s). Tests: {tests.stdout.strip().splitlines()[-1] if tests.stdout else 'no output'}.",
         "", "| run | device | photos | seconds (incl. start-up) | photos / s |", "|---|---|---|---|---|"]
lines += [f"| {r['run']} | {r['device']} | {r['photos']} | {r['seconds']} | {r['photos_per_s']} |" for r in rows]
(OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
