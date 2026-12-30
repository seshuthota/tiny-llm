"""Stage every checkpoint for the Hugging Face Hub repo (weights only), without using extra disk.

Weights (.safetensors) and metric/config JSON are hard-linked into _hf_upload/. Logs and train_args.json are
copied with absolute local paths rewritten as repo-relative ones. Not staged: .pt resume states (pickles),
deliverables.tar.gz (duplicates of extracted files), runs/_views, and raw token data (val_*.bin).

usage: python scripts/stage_hf_checkpoints.py [--out _hf_upload]
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ABS = re.compile(re.escape(str(REPO)) + r"/?")
HOME = re.compile(r"/home/[^/\s\"']+/")
TEXT = {".log", ".jsonl"}
LINK = {".safetensors", ".json"}

# (source dir, destination dir) — destination is relative to the upload root
MAP = [("checkpoints/developmental", "track1/baseline-9m-s42")]
for n in ["3m", "9m-s101", "9m-s202", "9m-modern", "18m", "18m-modern"]:
    MAP.append((f"runs/tinylm-t1-{n}", f"track1/t1-{n}"))
MAP.append(("runs/tinylm-25m-diloco", "track2-diloco/tinylm-25m-diloco"))
for n in ["depth_sweep", "grokking_mod97", "state_tracking", "hidden_progress_s42", "hidden_progress_s43"]:
    MAP.append((f"checkpoints_track3/{n}", f"track3/{n}"))
for a in ["py20-s42", "py20-s43", "py0-s42", "py0-s43"]:
    MAP.append((f"runs/local-24m-{a}", f"extension/local-24m-{a}"))
for n in ["e1-bs16k-s42", "e1-bs131k-s42", "e3-rep000", "e3-rep008", "e3-rep036", "e3-rep100"]:
    MAP.append((f"runs/{n}", f"circuit-dynamics/{n}"))
for s in range(44, 52):
    MAP.append((f"checkpoints_track3/e4_s{s}", f"circuit-dynamics/e4-precursor/s{s}"))
EXTRA = [("data/artifacts/tokenizer.json", "tokenizers/tinystories-10k/tokenizer.json"),
         ("data/artifacts_local_py20/tokenizer.json", "tokenizers/multidomain-16k/tokenizer.json")]


def sanitize(text: str) -> str:
    return HOME.sub("~/", ABS.sub("", text))


def stage(src: Path, dst: Path, counts: dict) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if src.suffix in TEXT or src.name == "train_args.json":
        dst.write_text(sanitize(src.read_text(errors="replace")))
        counts["sanitized"] += 1
    else:
        os.link(src, dst)
        counts["linked"] += 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "_hf_upload")
    args = ap.parse_args()
    if args.out.exists():
        shutil.rmtree(args.out)
    counts = {"linked": 0, "sanitized": 0}
    for s, d in MAP:
        root = REPO / s
        assert root.is_dir(), root
        for f in sorted(root.rglob("*")):
            if not f.is_file() or f.is_symlink():
                continue
            rel = f.relative_to(root)
            if f.suffix in {".pt", ".gz", ".bin"} or "_views" in rel.parts or f.name.startswith("DONE"):
                continue
            if f.suffix in LINK | TEXT:
                stage(f, args.out / d / rel, counts)
    for s, d in EXTRA:
        stage(REPO / s, args.out / d, counts)
    for c in sorted((REPO / "configs").glob("*.yaml")):
        stage(c, args.out / "configs" / c.name, counts)
    leftover = [str(p) for p in args.out.rglob("*") if p.is_file() and p.suffix not in LINK | TEXT | {".yaml"}]
    print(counts, "unexpected files:", leftover[:5])


if __name__ == "__main__":
    main()
