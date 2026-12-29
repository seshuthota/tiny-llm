"""Track 4: LLM judge (story grading) and auto-interp (neuron explanations + held-out detection scoring).

The judge is gpt-6.3-astra on Maritime's OpenAI-compatible LLM gateway, billed to the account's Maritime AI
(LLM) usage. Requests are stateless and sent from inside a Maritime agent VM (`maritime exec`), where the gateway key
lives; the response's `model` field is checked on every call. Every call's raw
reply is cached in results/track4/raw/, so a rerun resumes without paying twice. A budget guard reads
`maritime usage get` and stops when the account's LLM cost exceeds --budget-cents.

Inputs (from scripts/track4_prepare.py): results/track4/stories_blinded.jsonl, neuron_contexts.json.
Usage: python scripts/track4_judge.py --agent tinylm-judge [--only stories|neurons] [--limit N]
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import subprocess
import time
import uuid
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results/track4"
RAW = OUT / "raw"

STORY_RUBRIC = """You are grading short stories written by small children's-story language models. You will get {n} stories, each with an id. The first sentence(s) are a fixed prompt; grade only the model's continuation. Stories may stop mid-sentence because of a length limit: do NOT penalise an abrupt ending.

Score each story with integers 1-5 on four axes:
- grammar: 5 = fluent and grammatical; 1 = mostly ungrammatical.
- coherence: 5 = events follow logically and the story makes sense; 1 = random or contradictory events.
- consistency: 5 = characters, names, objects and genders stay consistent with the prompt and earlier text; 1 = frequent mix-ups (e.g. a character changes name or gender, objects change).
- creativity: 5 = original, interesting events for a children's story; 1 = empty or purely repetitive.

Reply with ONLY a JSON array, no prose, no code fences, no tool use: [{{"id": "...", "grammar": g, "coherence": c, "consistency": s, "creativity": r}}, ...] with one entry per story, in the same order.

STORIES:
{stories}"""

EXPLAIN_PROMPT = """You are interpreting one neuron of a small language model trained on web text, textbooks and Python code. Below are the text snippets where the neuron activates most strongly. In each snippet the token at which it fires is marked with [[double brackets]], followed by the activation value.

Write ONE short explanation (at most 15 words) of what this neuron detects, focusing on the marked tokens and their context. Reply with ONLY a JSON object: {{"explanation": "..."}}. No tool use.

SNIPPETS:
{snippets}"""

DETECT_PROMPT = """A neuron in a small language model has been described as: "{explanation}"

Below are {n} text snippets, each with one token marked in [[double brackets]]. For exactly {k} of them the neuron fires strongly at the marked token; for the others it does not. Using only the description, pick the {k} snippets where it most likely fires strongly.

Reply with ONLY a JSON object: {{"strong": [list of {k} snippet numbers]}}. No tool use.

SNIPPETS:
{snippets}"""


AGENT_ID = "184d8376-486f-44a8-8f2c-3c8102fdbd59"  # Maritime agent `tinylm-judge`; only used as a host for the key
MODEL = "gpt-6.3-astra"
USAGE: list[dict] = []
RESP_MODEL: dict = {}


def chat(agent: str, msg: str, retries: int = 3) -> str:
    """One stateless request to Maritime's OpenAI-compatible LLM gateway (/responses), sent from inside the agent VM
    so the gateway key never leaves it. `agent` is the agent id. Returns the output text; records token usage."""
    req = base64.b64encode(json.dumps({"model": MODEL, "input": msg}).encode()).decode()
    rf = f"/tmp/req_{uuid.uuid4().hex[:12]}.json"  # unique, so parallel runs on one VM don't collide
    cmd = (f'sh -c "echo {req} | base64 -d > {rf} && curl -s --max-time 500 $OPENAI_BASE_URL/responses '
           f'-H \\"Authorization: Bearer $OPENAI_API_KEY\\" -H \\"Content-Type: application/json\\" -d @{rf}; rm -f {rf}"')
    last = ""
    for a in range(retries):
        p = subprocess.run(["maritime", "exec", agent, "--body-json", json.dumps({"command": cmd})],
                           capture_output=True, text=True, timeout=600)
        out = "\n".join(l for l in p.stdout.splitlines() if not l.startswith("warning"))
        try:
            resp = json.loads(json.loads(out)["results"]["stdout"])
            assert (resp.get("model") or "").startswith(MODEL) and resp.get("status") == "completed", (resp.get("model"), resp.get("error"))
            text = "".join(c.get("text", "") for o in resp.get("output", []) for c in (o.get("content") or [])
                           if c.get("type") == "output_text")
            USAGE.append(resp.get("usage") or {})
            RESP_MODEL["last"] = resp.get("model")
            return text.strip()
        except Exception as e:  # noqa: BLE001
            last = f"{e} | {out[-300:]} {p.stderr[-200:]}"
            time.sleep(10 * (a + 1))
    raise RuntimeError(f"gateway call failed: {last}")


def parse_json(text: str):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    pairs = sorted((("[", "]"), ("{", "}")), key=lambda oc: (text.find(oc[0]) == -1, text.find(oc[0])))
    for opener, closer in pairs:  # outermost bracket type first
        i, j = text.find(opener), text.rfind(closer)
        if i != -1 and j > i:
            try:
                return json.loads(text[i:j + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"no JSON in reply: {text[:200]}")


def llm_cost_cents() -> float:
    p = subprocess.run(["maritime", "usage", "get", "--json"], capture_output=True, text=True, timeout=120)
    out = "\n".join(l for l in p.stdout.splitlines() if not l.startswith("warning"))
    return float(json.loads(out)["results"]["llmCostCents"])


def cached_call(agent: str, key: str, msg: str, validate, budget: float, state: dict):
    path = RAW / f"{key}.json"
    if path.exists():
        rec = json.loads(path.read_text())
        return rec["parsed"]
    if state["calls"] % 10 == 0:
        c = llm_cost_cents()
        state["cost"] = c
        print(f"  [budget] account LLM cost so far: {c:.1f} cents", flush=True)
        if c > budget:
            raise SystemExit(f"budget guard: LLM cost {c:.1f} cents > {budget} cents; stopping")
    for attempt in range(3):
        reply = chat(agent, msg)
        state["calls"] += 1
        try:
            parsed = parse_json(reply)
            validate(parsed)
            path.write_text(json.dumps({"key": key, "model": MODEL, "response_model": RESP_MODEL.get("last"), "reply": reply, "parsed": parsed,
                                        "usage": USAGE[-1] if USAGE else None}, indent=1))
            return parsed
        except (ValueError, AssertionError, KeyError, TypeError) as e:
            print(f"  {key}: bad reply ({e!r}): {reply[:200]!r}; retry {attempt + 1}", flush=True)
    raise RuntimeError(f"{key}: no valid reply after 3 attempts")


def grade_stories(agent, budget, state, batch=10, limit=None, src="stories_blinded.jsonl", prefix="stories", dst="story_grades.json"):
    stories = [json.loads(l) for l in (OUT / src).read_text().splitlines()]
    batches = [stories[i:i + batch] for i in range(0, len(stories), batch)]
    if limit:
        batches = batches[:limit]
    grades = {}
    for bi, b in enumerate(batches):
        body = "\n\n".join(f"[{s['id']}]\n{s['story']}" for s in b)
        ids = [s["id"] for s in b]

        def ok(p, ids=ids):
            assert isinstance(p, list) and [x["id"] for x in p] == ids
            for x in p:
                for k in ("grammar", "coherence", "consistency", "creativity"):
                    assert int(x[k]) in (1, 2, 3, 4, 5)

        res = cached_call(agent, f"{prefix}_{bi:03d}", STORY_RUBRIC.format(n=len(b), stories=body), ok, budget, state)
        for x in res:
            grades[x["id"]] = {k: int(x[k]) for k in ("grammar", "coherence", "consistency", "creativity")}
        print(f"{prefix} batch {bi + 1}/{len(batches)} done", flush=True)
    (OUT / dst).write_text(json.dumps(grades, indent=1))
    return grades


def label_neurons(agent, budget, state, limit=None):
    neurons = json.loads((OUT / "neuron_contexts.json").read_text())
    if limit:
        neurons = neurons[:limit]
    out = []
    for n in neurons:
        snips = "\n".join(f"- {c['text']!r}  (act {c['activation']})" for c in n["explain_contexts"])
        def ok_ex(p):
            assert isinstance(p, dict) and isinstance(p["explanation"], str) and p["explanation"].strip()

        ex = cached_call(agent, f"explain_{n['id']}", EXPLAIN_PROMPT.format(snippets=snips), ok_ex, budget, state)
        expl = ex["explanation"]
        hold = n["holdout"]
        k = sum(h["label"] for h in hold)
        hs = "\n".join(f"{i + 1}. {h['text']!r}" for i, h in enumerate(hold))

        def ok(p, k=k, n_h=len(hold)):
            # a pick of the wrong size is still scored (each snippet right/wrong), so accept 1..n_h-1 valid indices
            assert isinstance(p, dict) and 0 < len(set(int(i) for i in p["strong"])) < n_h
            assert all(1 <= int(i) <= n_h for i in p["strong"])

        det = cached_call(agent, f"detect_{n['id']}", DETECT_PROMPT.format(explanation=expl, n=len(hold), k=k, snippets=hs),
                          ok, budget, state)
        picked = {int(i) - 1 for i in det["strong"]}
        correct = sum(1 for i, h in enumerate(hold) if (i in picked) == bool(h["label"]))
        out.append({"id": n["id"], "kind": n["kind"], "cohens_d": n["cohens_d"], "explanation": expl,
                    "detection_acc": correct / len(hold), "n_holdout": len(hold), "n_picked": len(picked)})
        print(f"{n['id']:9s} {n['kind']:6s} acc={correct / len(hold):.2f}  {expl}", flush=True)
    (OUT / "neuron_labels.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    global MODEL, RAW
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default=AGENT_ID)
    ap.add_argument("--only", choices=["stories", "neurons", "extra"], default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--budget-cents", type=float, default=2500)
    ap.add_argument("--model", default=MODEL, help="gateway model id (checked on every response)")
    ap.add_argument("--tag", default=None, help="second-judge tag: caches in raw_{tag}/, writes *_{tag}.json")
    args = ap.parse_args()
    MODEL = args.model
    sfx = f"_{args.tag}" if args.tag else ""
    if args.tag:
        RAW = OUT / f"raw_{args.tag}"
    RAW.mkdir(parents=True, exist_ok=True)
    state = {"calls": 0, "cost": None}
    if args.only in (None, "stories"):
        grade_stories(args.agent, args.budget_cents, state, limit=args.limit, dst=f"story_grades{sfx}.json")
    if args.only in (None, "neurons"):
        label_neurons(args.agent, args.budget_cents, state, limit=args.limit)
    if args.only in (None, "extra") and (OUT / "extra_blinded.jsonl").exists():
        grade_stories(args.agent, args.budget_cents, state, limit=args.limit,
                      src="extra_blinded.jsonl", prefix="extra", dst=f"extra_grades{sfx}.json")
    print(f"new calls this run: {state['calls']}; account LLM cost now {llm_cost_cents():.1f} cents", flush=True)


if __name__ == "__main__":
    main()
