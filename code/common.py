"""Small helpers shared by the run_*.py scripts."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")            # one thread per worker process
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import pickle
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)
RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
WORKERS = int(os.environ.get("WORKERS", "5"))


def low_priority():
    """Let other programs on this computer go first (unless PRIORITY=normal is set)."""
    if os.environ.get("PRIORITY") == "normal":
        return
    if sys.platform == "win32":
        import ctypes
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)
    else:
        os.nice(10)


def run(job, todo, chunk=1, note=""):
    t, out = time.time(), []
    with ProcessPoolExecutor(WORKERS) as pool:
        for k, r in enumerate(pool.map(job, todo, chunksize=chunk), 1):
            out.append(r)
            if note and k % max(len(todo) // 4, 1) == 0:
                print(f"  {note}: {k} of {len(todo)}, {time.time() - t:.0f} s", flush=True)
    return out


def path(name):
    os.makedirs(RESULTS, exist_ok=True)
    return os.path.join(RESULTS, name)


def keep(name, data):
    with open(path(name), "wb") as f:
        pickle.dump(data, f)


def load(name):
    with open(path(name), "rb") as f:
        return pickle.load(f)


def plain(x):
    """Numbers and lists that JSON understands."""
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return plain(x.tolist())
    if isinstance(x, (np.integer, np.bool_)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), 6)
    return x


def write(name, data):
    with open(path(name), "w", encoding="utf-8") as f:
        json.dump(plain(data), f, indent=1)


def read(name):
    with open(path(name), encoding="utf-8") as f:
        return json.load(f)
