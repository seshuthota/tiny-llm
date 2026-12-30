"""Explainer video 6: "Same prompt, from 4M to 100M tokens" (site §2, §10).

    PYTHONPATH=. .venv-gpu/bin/python scripts/videos/stories.py

Numbers and stories come from scripts/videos/data/story.json (scripts/videos/story_data.py),
which reads results/track4/ and results/developmental_eval.jsonl (REPORT.md §2.1, §2.6, §5).
The example prompt was chosen because its change is easy to see; the video says so and gives
the averages over all 50 prompts.
"""
from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import C, Scene, blank_ax, build, lerp, pct, tag  # noqa: E402

D = json.load(open(Path(__file__).resolve().parent / "data/story.json"))
SERIES = "Explainer · Does a model keep improving when the tests say it has stopped?"
M = D["models"]
NICE = {M[0]: "4 million tokens", M[1]: "12 million tokens", M[2]: "50 million tokens", M[3]: "100 million tokens"}
CUR = D["curve"]


def story_box(fig, c, model, typing_k=1, typing_dur=8.0):
    ex = D["example"][model]
    prompt = ex["prompt"]
    rest = ex["story"][len(prompt):] if ex["story"].startswith(prompt) else ex["story"]
    frac = c.prog(typing_k, typing_dur) if c.k >= typing_k else 0.0
    text = prompt + rest[: int(len(rest) * frac)]
    lines = []
    for para in text.split("\n"):
        lines += textwrap.wrap(para, 84) or [""]
    out = []
    for l in lines:
        if not (l == "" and out and out[-1] == ""):
            out.append(l)
    ax = blank_ax(fig, (0.04, 0.17, 0.72, 0.62))
    ax.add_patch(plt.Rectangle((0.0, 0.0), 1.0, 1.0, facecolor=C["panel"], edgecolor=C["line"], lw=1.5, transform=ax.transAxes))
    ax.text(0.0, 1.03, "The opening we gave: \u201c" + prompt.strip() + "\u201d", fontsize=12, color=C["muted"], va="bottom")
    ax.text(0.02, 0.97, "\n".join(out[:14]), va="top", fontsize=12.5, family="DejaVu Sans Mono", linespacing=1.35)
    tx = fig.add_axes([0.79, 0.18, 0.19, 0.64]); tx.axis("off")
    tx.text(0, 0.98, f"after\n{NICE[model]}", fontsize=17, weight="bold", color=C["accent"], va="top")
    if c.k >= typing_k + 1:
        q = c.prog(typing_k + 1, 1.0)
        g = ex["grades"]
        tx.text(0, 0.70, f"judge's score\n{ex['mean']:.2f} / 5", fontsize=16, va="top", alpha=q, weight="bold")
        tx.text(0, 0.46, "\n".join(f"{a}: {g[a]}" for a in ("grammar", "coherence", "consistency", "creativity")),
                fontsize=13, va="top", alpha=q, color=C["muted"], linespacing=1.5)


def s_intro(fig, c):
    ax = blank_ax(fig)
    ax.text(0.5, 0.66, "Does a model keep improving\nwhen the tests say it has stopped?", ha="center", fontsize=32, weight="bold", va="center")
    ax.text(0.5, 0.40, "One story opening, written by the same model at four stages of training", ha="center", fontsize=18, color=C["muted"])


def s_model(fig, c):
    ax = blank_ax(fig)
    lines = [(1, "Model: 9 million parameters, trained on TinyStories"),
             (2, "TinyStories: simple children's stories, written to help train very small models"),
             (3, "We saved copies of the model throughout training, so we can go back\nand look at it at any stage.")]
    for j, (k, s) in enumerate(lines):
        if c.k >= k:
            ax.text(0.04, 0.85 - j * 0.2, s, fontsize=19, va="top", alpha=c.prog(k, 1.0))


def s_puzzle(fig, c):
    bx = fig.add_axes([0.08, 0.24, 0.60, 0.55])
    x = np.array([r["tokens"] for r in CUR]) / 1e6
    acc = np.array([r["diag_acc"] for r in CUR]); loss = np.array([r["val_loss"] for r in CUR])
    m = x > 0
    bx.plot(x[m], acc[m], "-o", color=C["accent"], lw=3, label="diagnostic test accuracy (left)")
    bx.set_xscale("log"); bx.set_ylim(0.4, 1.0); bx.set_xlabel("training tokens (millions, log scale)")
    bx.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    b2 = bx.twinx()
    q = c.prog(3, 1.2) if c.k >= 3 else 0
    b2.plot(x[m], loss[m], "--", color=C["accent2"], lw=2.5, alpha=q, label="loss (right, lower is better)")
    b2.set_ylim(1.5, 4.5); b2.set_ylabel("loss", color=C["accent2"])
    if c.k >= 2:
        bx.axvspan(12, 100, color=C["accent"], alpha=0.07 * c.prog(2, 1.0))
    bx.legend(frameon=False, fontsize=12, loc="lower left"); b2.legend(frameon=False, fontsize=12, loc="upper right")
    bx.spines[["top"]].set_visible(False)
    a = D["at"]
    tx = fig.add_axes([0.74, 0.24, 0.24, 0.55]); tx.axis("off")
    if c.k >= 2:
        tx.text(0, 0.95, f"Test accuracy\n12M: {pct(a[M[1]]['diag_acc'])}\n100M: {pct(a[M[3]]['diag_acc'])}", fontsize=15, va="top", color=C["accent"], alpha=c.prog(2, 1.0))
    if c.k >= 3:
        tx.text(0, 0.50, f"Loss\n12M: {a[M[1]]['val_loss']:.2f}\n100M: {a[M[3]]['val_loss']:.2f}", fontsize=15, va="top", color=C["accent2"], alpha=q)


def s_judge(fig, c):
    ax = blank_ax(fig)
    steps = [(1, "1. Give the model the same 50 story openings, at four stages of training."),
             (2, "2. Add stories from six other models, and 50 real TinyStories stories as a reference."),
             (3, f"3. Shuffle everything and hide who wrote what."),
             (4, f"4. An AI judge ({D['judge'].split(' (')[0]}) scores each story from 1 to 5 on\n    grammar, coherence, consistency and creativity."),
             (5, "5. A second AI judge scores them all again, as a check.")]
    for j, (k, s) in enumerate(steps):
        if c.k >= k:
            ax.text(0.04, 0.92 - j * 0.18, s, fontsize=18, va="top", alpha=c.prog(k, 1.0))


def s_story(model):
    return lambda fig, c: story_box(fig, c, model)


def s_averages(fig, c):
    bx = fig.add_axes([0.08, 0.24, 0.55, 0.55])
    toks = [D["judged"][m]["tokens"] / 1e6 for m in M]
    j1 = [D["judged"][m]["overall"] for m in M]; j2 = [D["judged2"][m] for m in M]
    acc = [D["at"][m]["diag_acc"] for m in M]
    p = c.prog(1, 2.0)
    n = max(1, int(round(p * 4)))
    bx.plot(toks[:n], j1[:n], "-o", color=C["accent"], lw=3, label="judge 1 (average of 50 stories)")
    if c.k >= 2:
        bx.plot(toks, j2, "--o", color=C["good"], lw=2.5, alpha=c.prog(2, 1.0), label="judge 2")
    if c.k >= 3:
        bx.axhline(D["reference"]["overall"], color=C["muted"], ls=":", lw=1.5, alpha=c.prog(3, 1.0))
        bx.text(4.2, D["reference"]["overall"] + 0.07, f"real TinyStories stories: {D['reference']['overall']:.2f}", fontsize=12, color=C["muted"], alpha=c.prog(3, 1.0))
    bx.set_xscale("log"); bx.set_xticks(toks, ["4M", "12M", "50M", "100M"]); bx.set_ylim(0.8, 4.8)
    bx.set_ylabel("judged story quality (1–5)"); bx.set_xlabel("training tokens")
    bx.legend(frameon=False, fontsize=12, loc="lower right"); bx.spines[["top", "right"]].set_visible(False)
    tx = fig.add_axes([0.68, 0.24, 0.30, 0.55]); tx.axis("off")
    if c.k >= 1:
        tx.text(0, 0.95, "Judge 1: " + " → ".join(f"{v:.2f}" for v in j1), fontsize=14, va="top", color=C["accent"], alpha=p)
    if c.k >= 2:
        tx.text(0, 0.82, "Judge 2: " + " → ".join(f"{v:.2f}" for v in j2), fontsize=14, va="top", color=C["good"], alpha=c.prog(2, 1.0))
    if c.k >= 4:
        tx.text(0, 0.55, "Test accuracy at the same points:\n" + " → ".join(pct(a) for a in acc), fontsize=14, va="top", color=C["muted"], alpha=c.prog(4, 1.0))


def s_why(fig, c):
    ax = blank_ax(fig)
    pts = [(1, "Our 200 test questions check a few specific skills,\nlike who “she” refers to, or what happens after an event."),
           (2, "Once the model has those skills, the test has nothing more to measure."),
           (3, "Meanwhile, the model keeps improving at things the test doesn't check:\nrare words, remembering characters, keeping a story on track."),
           (4, "Loss on a character's name when it comes back later: 3.72 → 1.59 (12M → 100M).")]
    for j, (k, s) in enumerate(pts):
        if c.k >= k:
            ax.text(0.04, 0.92 - j * 0.22, s, fontsize=18, va="top", alpha=c.prog(k, 1.0), color=C["accent"] if k == 4 else C["ink"])


def s_axes(fig, c):
    bx = fig.add_axes([0.10, 0.24, 0.55, 0.55])
    axes = ["grammar", "coherence", "consistency", "creativity"]
    fin = D["judged"][M[3]]; ref = D["reference"]
    xs = np.arange(4)
    p = c.prog(1, 1.5)
    bx.bar(xs - 0.2, [fin[a] * p for a in axes], width=0.38, color=C["accent"], label="our model at 100M tokens")
    if c.k >= 2:
        bx.bar(xs + 0.2, [ref[a] * c.prog(2, 1.5) for a in axes], width=0.38, color=C["line"], label="real TinyStories")
    for i, a in enumerate(axes):
        if p > 0.9:
            bx.text(i - 0.2, fin[a] + 0.07, f"{fin[a]:.2f}", ha="center", fontsize=12)
    bx.set_xticks(xs, axes, fontsize=13); bx.set_ylim(0, 6.2); bx.set_yticks(range(6)); bx.set_ylabel("judge 1 score (1–5)")
    bx.legend(frameon=False, fontsize=12, loc="upper center", ncol=2); bx.spines[["top", "right"]].set_visible(False)
    tx = fig.add_axes([0.70, 0.24, 0.28, 0.55]); tx.axis("off")
    if c.k >= 3:
        tx.text(0, 0.9, "Grammar: closest to real stories.\nCoherence and creativity:\nthe biggest gaps.", fontsize=15, va="top", alpha=c.prog(3, 1.0))


def s_lesson(fig, c):
    ax = blank_ax(fig)
    pts = [(1, "A flat test score does not mean the model has stopped learning."),
           (2, "Narrow tests saturate; measure broadly, for example with judged samples."),
           (3, "Plain loss tracked story quality well across our seven final models.")]
    for j, (k, s) in enumerate(pts):
        if c.k >= k:
            ax.text(0.04, 0.85 - j * 0.22, s, fontsize=20, va="top", alpha=c.prog(k, 1.0))


def s_summary(fig, c):
    ax = blank_ax(fig)
    pts = ["Our diagnostic test stopped improving after about 12 million tokens.",
           "But the same story opening went from nonsense, to a muddled story,\nto a short, coherent story with a problem and a solution.",
           "Two AI judges agree: average quality rose from about 1 to about 3 out of 5.",
           "The test saturated; the model kept learning things it doesn't measure."]
    for i, s in enumerate(pts):
        if c.k >= i:
            ax.text(0.04, 0.88 - i * 0.2, "•  " + s, fontsize=18, va="top", alpha=c.prog(i, 1.0))


ex = D["example"]
SCENES = [
    Scene("Introduction", [
        "When a model stops improving on our tests, has it really stopped learning?",
        "In this video, we follow one small model through training, and read the stories it writes at four different stages, to find out.",
    ], s_intro),
    Scene("The model", [
        "First, the model.",
        "It has nine million parameters, which is tiny by modern standards.",
        "It was trained on a collection called TinyStories: simple children's stories, written specially to help train very small models.",
        "During training, we saved copies of the model at many stages, so that we can go back and look at it at any point.",
    ], s_model),
    Scene("The puzzle", [
        "To check what the model has learned, we wrote a test of two hundred short questions, covering skills like working out who she refers to, or what happens after an event.",
        "On this test, accuracy rises quickly, and then goes flat after about twelve million tokens of training. From there to the end, at one hundred million tokens, it only creeps from eighty four to eighty six percent.",
        "And yet the loss, the model's own measure of how well it predicts text, keeps falling the whole time.",
        "So what is the model learning during that long flat stretch? Or has it really stopped?",
    ], s_puzzle),
    Scene("Asking a judge", [
        "To find out, we asked the model to write stories, and had them graded.",
        "We gave it the same fifty story openings at four stages of training.",
        "We mixed in stories from six other models, and fifty real stories from TinyStories itself, as a reference.",
        "Then we shuffled everything, and hid which model wrote which story.",
        "An AI judge scored every story from one to five, on grammar, on coherence, meaning whether it makes sense, on consistency, meaning whether characters and facts stay the same, and on creativity.",
        "Later, a second AI judge scored all of them again, as a check.",
    ], s_judge),
    Scene("After 4 million tokens", [
        "Here is one story opening, written by the model at each stage. We picked this one because the change is especially easy to see. It is one of the clearest examples, not a typical one.",
        "The opening is: there was a small dog who lived in a big house. Every morning, the dog. After four million tokens of training, here is how the model continues.",
        "It knows many words, and some pieces of grammar. But the sentences do not make sense, and characters like a caterpillar and a bear appear out of nowhere. The judge gives it one out of five on everything.",
    ], s_story(M[0])),
    Scene("After 12 million tokens", [
        "After twelve million tokens, around where our test went flat.",
        "Now the sentences are proper sentences, and there is a dog, a park, and a new friend.",
        "But the story is muddled. The dog plays with the dog, and the dog gives the dog a new name. It is hard to tell who is who. The judge's average is two and a quarter.",
    ], s_story(M[1])),
    Scene("After 50 million tokens", [
        "After fifty million tokens.",
        "Now there is a real story shape: an adventure, a walk in the woods, and dialogue.",
        "But the characters still slip. The dog turns into a cat, and then we get the cat and the cat. The judge's average is three.",
    ], s_story(M[2])),
    Scene("After 100 million tokens", [
        "And after one hundred million tokens, at the end of training.",
        "Now it is a coherent little story. The dog finds a broken door and is sad. A girl offers to help. They fix it together, with glue and a new knob, and the dog thanks her.",
        "There is a problem, a helper, and a solution, and the characters stay the same throughout. The judge's average is four and a quarter.",
    ], s_story(M[3])),
    Scene("Across all fifty openings", [
        "That was one example. Here are the averages over all fifty story openings.",
        "The first judge's average rises from about one point one after four million tokens, to two point one after twelve million, to two point eight after fifty million, and to three point zero at the end.",
        "The second judge, scoring the same stories without seeing the first judge's scores, gives almost the same numbers.",
        "For comparison, real TinyStories stories score about four point four. So there is still a big gap.",
        "Meanwhile, accuracy on our two hundred questions barely moved after twelve million tokens. The stories kept getting better long after the test went flat.",
    ], s_averages),
    Scene("Why the test went flat", [
        "Why did our test stop showing progress?",
        "It checks a few specific skills, such as working out who she refers to, or what happens after an event.",
        "Once the model has learned those skills, the test has nothing more to measure.",
        "But the model keeps getting better at things the test does not check: using rare words, remembering characters, and keeping a story on track.",
        "For example, when a character's name comes back later in a story, the model's surprise at that name falls from three point seven two to one point five nine, between twelve and one hundred million tokens.",
    ], s_why),
    Scene("Where the gaps are", [
        "Where is the model still weak?",
        "Here are the judge's scores for the model at the end of training, on each of the four qualities.",
        "And here are the scores for real TinyStories stories.",
        "Grammar is the closest to real stories. Coherence and creativity show the biggest gaps: the model can write correct sentences more easily than a story that hangs together, or one that surprises.",
    ], s_axes),
    Scene("The lesson", [
        "So what is the lesson?",
        "A flat score on a test does not mean the model has stopped learning. It may simply mean that the test has run out of things to measure.",
        "Narrow tests are useful for finding specific skills, but to track overall progress, it helps to measure broadly, for example by reading and judging what the model actually writes.",
        "And in our experiments, the plain loss turned out to be a good guide: it ranked our seven final models in nearly the same order as the judges did.",
    ], s_lesson),
    Scene("Summary", [
        "To sum up. Our diagnostic test stopped improving after about twelve million tokens.",
        "But the same story opening went from nonsense, to a muddled story, to a short, coherent story with a problem and a solution.",
        "Two AI judges agree that average quality rose from about one to about three out of five.",
        "The test had saturated, while the model kept on learning things that the test does not measure.",
    ], s_summary),
]

if __name__ == "__main__":
    build("stories", SERIES, SCENES, poster_at=8.0)
