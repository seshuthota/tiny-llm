"""Run a Python script with a cap on this process's share of GPU memory, so a side job running next to a training
run fails on its own instead of taking memory the trainer needs.
usage: python scripts/gpu_capped.py <fraction> <script.py> [args...]"""
import runpy
import sys

import torch

frac = float(sys.argv[1])
torch.cuda.set_per_process_memory_fraction(frac)
sys.argv = sys.argv[2:]
runpy.run_path(sys.argv[0], run_name="__main__")
