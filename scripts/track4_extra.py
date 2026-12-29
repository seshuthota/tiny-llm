"""Track 4 calibration set: 50 real TinyStories validation stories (truncated to model-output length) plus 50
model stories re-graded in different batches (judge test-retest). Blinded, shuffled, written to
results/track4/extra_blinded.jsonl with key extra_key.json. Graded by track4_judge.py --only extra.
"""
import json
import random
from pathlib import Path

from tokenizers import Tokenizer

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results/track4"
tok = Tokenizer.from_file(str(REPO / "data/artifacts/tokenizer.json"))
rng = random.Random(23)

val = json.loads((REPO / "results/followups/tinystories_val_200.json").read_text())
refs = []
for s in val:
    ids = tok.encode(s.strip()).ids
    if len(ids) >= 80:
        refs.append(tok.decode(ids[:135]))
    if len(refs) == 50:
        break
stories = [json.loads(l) for l in (OUT / "stories_blinded.jsonl").read_text().splitlines()]
retest = rng.sample(stories, 50)

rows = [{"story": r, "kind": "reference"} for r in refs] + [{"story": s["story"], "kind": "retest", "orig_id": s["id"]} for s in retest]
rng.shuffle(rows)
ids = rng.sample(range(10_000, 99_999), len(rows))
blinded, key = [], {}
for i, r in zip(ids, rows):
    blinded.append({"id": f"X{i}", "story": r["story"]})
    key[f"X{i}"] = {k: v for k, v in r.items() if k != "story"}
(OUT / "extra_blinded.jsonl").write_text("".join(json.dumps(b) + "\n" for b in blinded))
(OUT / "extra_key.json").write_text(json.dumps(key, indent=1))
print(len(blinded), "calibration stories;", sum(r["kind"] == "reference" for r in rows), "reference")
