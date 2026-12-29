"""Small shared helpers: device, random seed, run log, command-line options."""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from config import CFG, METHODS

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = device.type == "cuda"             # mixed precision, only on GPU
_log_file = None


def make_scaler():
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=AMP)
    return torch.cuda.amp.GradScaler(enabled=AMP)        # PyTorch 1.13


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pct(fraction):
    return f"{fraction * 100:g}%"


def file_name(method):
    return method.replace(" + ", "_").replace(" ", "_")


def encoder_path(out, method, seed):
    return out / "encoders" / f"{file_name(method)}_seed{seed}.pt"


def log(message):
    """Print and keep a dated record of the run in results/run_log.txt."""
    print(message, flush=True)
    if _log_file:
        with open(_log_file, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {message}\n")


def get_args(description):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--data", type=Path, default=Path("dataset"), help="folder with Training/ and Testing/")
    ap.add_argument("--out", type=Path, default=Path("results"), help="folder for all results")
    ap.add_argument("--seeds", type=int, default=3, help="how many times to repeat everything")
    ap.add_argument("--allow_cpu", action="store_true", help="run without a GPU (can take days)")
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS, help="run only these methods")
    return ap.parse_args()


def show_device():
    print("Device:", torch.cuda.get_device_name(0) if AMP else "CPU")
    if not AMP:
        print("PyTorch cannot see an NVIDIA GPU. If this PC has one, install the GPU version:\n"
              "  pip uninstall -y torch torchvision\n"
              "  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121")


def start_run(args, step):
    """Check the GPU and settings, and open the run log."""
    global _log_file
    show_device()
    if not AMP and not args.allow_cpu:
        raise SystemExit("Stopped. Use --allow_cpu to run on the CPU anyway.")
    args.out.mkdir(parents=True, exist_ok=True)
    # Never mix runs made with different settings.
    cfg, saved = json.loads(json.dumps(CFG)), args.out / "config.json"
    if saved.exists() and json.loads(saved.read_text()) != cfg:
        raise SystemExit(f"Settings changed since '{args.out}' was created. Use a new folder: --out results2")
    saved.write_text(json.dumps(cfg))
    _log_file = args.out / "run_log.txt"
    log(f"Start {step} | {torch.cuda.get_device_name(0) if AMP else 'CPU'} | PyTorch {torch.__version__} | {args.seeds} seed(s)")
