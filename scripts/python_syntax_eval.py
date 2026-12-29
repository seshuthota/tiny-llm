"""EXTENSION_PLAN Exp A: is the model's Python syntactically valid? (`ast.parse` success rate)

10 fixed function-header prompts x 10 nucleus samples (T 0.8, top-p 0.9, <= 192 new tokens, stop at EOS).
The completion is cut at the first non-blank line that starts at column 0 (the function has ended), then
`ast.parse(prompt + body)` is tried. A sample that hits the token limit inside the function, or whose body has no statement (the prompt's docstring
alone already parses), counts as a failure.

Usage: PYTHONPATH=. .venv-gpu/bin/python scripts/python_syntax_eval.py --run-dir runs/local-24m-py20-s42 \
          --tokens 360e6 1e9 --out results/extension/python_syntax.json [--label py20-s42]
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from tokenizers import Tokenizer

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from model.config import ModelConfig  # noqa: E402
from scripts.eval_track2 import list_track2_checkpoints, load_model, parse_round_and_tokens  # noqa: E402

PROMPTS = [
    'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n',
    'def is_prime(n):\n    """Check whether n is a prime number."""\n',
    'def read_json(path):\n    """Load a JSON file and return its contents."""\n',
    'def flatten(items):\n    """Flatten a nested list into a single list."""\n',
    'def count_words(text):\n    """Return a dict mapping each word to its count."""\n',
    'def merge_dicts(a, b):\n    """Merge two dictionaries; values in b win."""\n',
    'def reverse_string(s):\n    """Return the string s reversed."""\n',
    'def mean(values):\n    """Compute the arithmetic mean of a list of numbers."""\n',
    'def get_extension(filename):\n    """Return the file extension of filename."""\n',
    'def chunk(lst, size):\n    """Split lst into chunks of the given size."""\n',
]


@torch.no_grad()
def sample(model, tok, prompt, dev, seed, max_new=192, temperature=0.8, top_p=0.9):
    g = torch.Generator(device=dev).manual_seed(seed)
    eos = int(model.config.eos_token_id)
    x = torch.tensor([[eos] + tok.encode(prompt).ids], dtype=torch.long, device=dev)
    n0 = x.shape[1]
    for _ in range(max_new):
        logits, _ = model(x[:, -model.config.seq_len:])
        probs = F.softmax(logits[0, -1].float() / temperature, dim=-1)
        sp, si = torch.sort(probs, descending=True)
        sp[(torch.cumsum(sp, -1) - sp) > top_p] = 0.0
        nxt = si[torch.multinomial(sp / sp.sum(), 1, generator=g)]
        if int(nxt) == eos:
            return tok.decode(x[0, n0:].tolist()), "eos"
        x = torch.cat([x, nxt.view(1, 1)], 1)
    return tok.decode(x[0, n0:].tolist()), "limit"


def function_body(completion: str):
    lines, body, ended = completion.split("\n"), [], False
    for ln in lines:
        if body and ln.strip() and not ln[0].isspace():
            ended = True
            break
        body.append(ln)
    return "\n".join(body), ended


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=REPO / "configs/tinylm_25m_diloco.yaml")
    ap.add_argument("--tokenizer", type=Path, default=REPO / "runs/tinylm-25m-diloco/data/artifacts_multidomain/tokenizer.json")
    ap.add_argument("--tokens", type=float, nargs="+", required=True)
    ap.add_argument("--label", default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    dev = torch.device("cuda")
    tok = Tokenizer.from_file(str(args.tokenizer))
    cfg = ModelConfig.from_dict(yaml.safe_load(args.config.read_text())["model"])
    ckpts = list_track2_checkpoints(args.run_dir)
    res = json.loads(args.out.read_text()) if args.out.exists() else {}
    label = args.label or args.run_dir.name
    for t in args.tokens:
        c = min(ckpts, key=lambda p: abs(parse_round_and_tokens(p)[1] - t))
        m = load_model(cfg, c, dev)
        ok = ended = 0
        examples = []
        for pi, p in enumerate(PROMPTS):
            for s in range(10):
                comp, stop = sample(m, tok, p, dev, seed=1000 * pi + s)
                body, fn_ended = function_body(comp)
                fn_closed = fn_ended or stop == "eos"
                has_code = any(ln.strip() and not ln.strip().startswith("#") for ln in body.split("\n"))
                try:
                    ast.parse(p + body)
                    parsed = fn_closed and has_code  # an empty body is valid (the docstring) but proves nothing
                except SyntaxError:
                    parsed = False
                ok += parsed
                ended += fn_closed
                if s == 0:
                    examples.append({"prompt": p, "body": body[:400], "parsed": parsed})
        key = f"{label}@{parse_round_and_tokens(c)[1]}"
        res[key] = {"checkpoint": c.name, "tokens": parse_round_and_tokens(c)[1], "n": 10 * len(PROMPTS),
                    "ast_parse_rate": ok / (10 * len(PROMPTS)), "function_closed_rate": ended / (10 * len(PROMPTS)),
                    "examples": examples}
        print(f"{key}: ast.parse {ok}/{10 * len(PROMPTS)}, function closed {ended}", flush=True)
        del m
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
