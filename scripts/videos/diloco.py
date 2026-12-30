"""Explainer video 3: "Two ways to train: ordinary training vs DiLoCo" (site §9, §11).

    PYTHONPATH=. .venv-gpu/bin/python scripts/videos/diloco.py

Numbers come from scripts/videos/data/extension.json (scripts/videos/extension_data.py):
the Track 2 DiLoCo run (results/track2/track2_eval.json, configs/tinylm_25m_diloco.yaml)
and the single-GPU AdamW run local-24m-py20-s42 (results/extension/). The landscape
pictures are schematic illustrations, not model data.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import C, Scene, blank_ax, build, lerp, tag  # noqa: E402

D = json.load(open(Path(__file__).resolve().parent / "data/extension.json"))
SERIES = "Explainer · Two ways to train"
DL = D["diloco"]
LOCAL = D["runs"]["local-24m-py20-s42"]["curves"]
T2 = D["track2"]["curves"]
STEPS_LOCAL = D["adamw_steps_360M"]
STEPS_WORKER = DL["rounds"] * DL["inner_steps"]

# ---------------------------------------------------------------- toy landscape (illustration)
def f(x, y):
    return 0.15 * (x - 2.2) ** 2 + 1.2 * (y - 0.4 * np.sin(1.3 * x)) ** 2


def grad(x, y):
    dy = 2.4 * (y - 0.4 * np.sin(1.3 * x))
    dx = 0.3 * (x - 2.2) + dy * (-0.4 * 1.3 * np.cos(1.3 * x))
    return np.array([dx, dy])


def sgd_path(start, n, lr=0.12, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    p = np.array(start, float); out = [p.copy()]
    for _ in range(n):
        p = p - lr * (grad(*p) + noise * rng.normal(size=2))
        out.append(p.copy())
    return np.array(out)


START = (-2.6, 1.6)
XX, YY = np.meshgrid(np.linspace(-3.2, 3.2, 160), np.linspace(-1.6, 2.2, 120))
ZZ = f(XX, YY)


def landscape(ax):
    ax.contourf(XX, YY, ZZ, levels=18, cmap="Blues_r", alpha=0.55)
    ax.contour(XX, YY, ZZ, levels=18, colors="white", linewidths=0.6, alpha=0.7)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.plot([2.2], [0.4 * np.sin(1.3 * 2.2)], marker="*", ms=16, color=C["good"])


SGD = sgd_path(START, 60, lr=0.18)


def diloco_rounds(n_rounds=6, workers=8, inner=6, lr=0.18, noise=0.8):
    """Each round: workers take `inner` noisy steps from the shared point; the shared point moves by the average change."""
    shared = np.array(START, float)
    rounds = []
    for r in range(n_rounds):
        paths = [sgd_path(shared, inner, lr=lr, noise=noise, seed=100 * r + w) for w in range(workers)]
        avg = np.mean([p[-1] - shared for p in paths], axis=0)
        new = shared + 0.7 * avg
        rounds.append((shared.copy(), paths, new.copy()))
        shared = new
    return rounds


ROUNDS = diloco_rounds()


# ---------------------------------------------------------------- scenes
def s_intro(fig, c):
    ax = blank_ax(fig)
    ax.text(0.5, 0.66, "Two ways to train a model", ha="center", fontsize=38, weight="bold")
    ax.text(0.5, 0.52, "Ordinary training on one machine, and DiLoCo across many", ha="center", fontsize=19, color=C["muted"])
    if c.k >= 1:
        p = c.prog(1, 1.2)
        ax.text(0.30, 0.30, "≈36M tokens", ha="center", fontsize=26, weight="bold", color=C["accent"], alpha=p)
        ax.text(0.30, 0.22, "new runs: copying starts", ha="center", fontsize=14, color=C["muted"], alpha=p)
        ax.text(0.70, 0.30, "≈229M tokens", ha="center", fontsize=26, weight="bold", color=C["muted"], alpha=p)
        ax.text(0.70, 0.22, "earlier cloud run", ha="center", fontsize=14, color=C["muted"], alpha=p)


def s_training(fig, c):
    ax = fig.add_axes([0.05, 0.17, 0.55, 0.68])
    landscape(ax)
    tag(ax)
    if c.k >= 3:
        n = int(lerp(1, len(SGD), c.span(3, len(c.starts) - 1)))
        ax.plot(SGD[:n, 0], SGD[:n, 1], "-o", color=C["accent2"], ms=4, lw=1.8)
    ax.plot([START[0]], [START[1]], "o", color=C["ink"], ms=9)
    tx = fig.add_axes([0.63, 0.17, 0.35, 0.68]); tx.axis("off")
    lines = [(1, "Weights: 24 million numbers.\nRandom at the start."),
             (2, "Loss: how wrong the guesses are.\nLower is better (the star)."),
             (3, "One step: look at a batch of text,\nwork out which way is downhill,\nmove a little."),
             (4, "Repeat, many thousands of times.")]
    y = 0.95
    for k, s in lines:
        if c.k >= k:
            tx.text(0, y, s, fontsize=16, va="top", alpha=c.prog(k, 1.0))
        y -= 0.1 + 0.07 * s.count("\n") + 0.06


def s_ordinary(fig, c):
    ax = fig.add_axes([0.05, 0.17, 0.55, 0.68])
    landscape(ax); tag(ax)
    ax.plot(SGD[:, 0], SGD[:, 1], "-o", color=C["accent2"], ms=4, lw=1.8)
    ax.plot([START[0]], [START[1]], "o", color=C["ink"], ms=9)
    tx = fig.add_axes([0.63, 0.17, 0.35, 0.68]); tx.axis("off")
    if c.k >= 1:
        tx.text(0, 0.92, "1 machine with a graphics card", fontsize=17, va="top", alpha=c.prog(1, 1.0))
        tx.text(0, 0.80, f"{DL['tokens_per_update']:,} tokens per step", fontsize=17, va="top", alpha=c.prog(1, 1.0))
    if c.k >= 2:
        n = int(lerp(0, STEPS_LOCAL, c.prog(2, 3.0)))
        tx.text(0, 0.62, f"{n:,}", fontsize=40, weight="bold", color=C["accent2"], va="top")
        tx.text(0, 0.47, "steps in a row for 360M tokens", fontsize=15, va="top", color=C["muted"])
    if c.k >= 3:
        tx.text(0, 0.30, "Each step starts exactly\nwhere the last one ended.", fontsize=16, va="top", alpha=c.prog(3, 1.0))


def s_why(fig, c):
    ax = blank_ax(fig); tag(ax)
    p = c.prog(1, 1.5)
    for i in range(8):
        x = 0.10 + (i % 4) * 0.12; y = 0.70 - (i // 4) * 0.25
        ax.add_patch(plt.Rectangle((x, y), 0.08, 0.14, facecolor=C["panel"], edgecolor=C["accent"], lw=2, alpha=p, transform=ax.transAxes))
        ax.text(x + 0.04, y + 0.07, "CPU", ha="center", va="center", fontsize=12, alpha=p)
    if c.k >= 2:
        q = c.prog(2, 1.5)
        for i in range(7):
            x0 = 0.18 + (i % 3) * 0.12
            ax.plot([x0, x0 + 0.04], [0.77, 0.77], color=C["bad"], lw=2, ls=":", alpha=q, transform=ax.transAxes)
        ax.text(0.30, 0.30, "slow links: sharing after every step\nwould mean mostly waiting", ha="center", fontsize=15, color=C["bad"], alpha=q)
    if c.k >= 3:
        ax.text(0.62, 0.70, "DiLoCo", fontsize=34, weight="bold", color=C["accent"], alpha=c.prog(3, 1.0))
        ax.text(0.62, 0.60, "Distributed Low-Communication training", fontsize=16, color=C["muted"], alpha=c.prog(3, 1.0))
        ax.text(0.62, 0.48, "Share rarely, train locally in between.", fontsize=16, alpha=c.prog(3, 1.0))


def s_how(fig, c):
    ax = fig.add_axes([0.05, 0.17, 0.55, 0.68])
    landscape(ax); tag(ax)
    # Which round to show and how far into it
    k = c.k
    shared, paths, new = ROUNDS[0]
    # phase: 1 copies, 2 local steps, 3 drift, 4 send moves, 5 average+momentum, 6 next rounds
    if k >= 2:
        steps = int(lerp(1, paths[0].shape[0], c.prog(2, 3.0)))
        for pth in paths:
            ax.plot(pth[:steps, 0], pth[:steps, 1], "-", color=C["accent2"], lw=1.4, alpha=0.8)
            ax.plot(pth[steps - 1, 0], pth[steps - 1, 1], "o", color=C["accent2"], ms=4)
    if k >= 4:
        for pth in paths:
            ax.annotate("", xy=pth[-1], xytext=shared, arrowprops=dict(arrowstyle="-|>", color=C["muted"], lw=1, alpha=0.6 * c.prog(4, 1.0)))
    if k >= 5:
        ax.annotate("", xy=new, xytext=shared, arrowprops=dict(arrowstyle="-|>", color=C["ink"], lw=3, alpha=c.prog(5, 1.0)))
    if k >= 6:
        nshow = 1 + int(lerp(0, len(ROUNDS) - 1, c.prog(6, 4.0)))
        pts = [ROUNDS[0][0]] + [r[2] for r in ROUNDS[:nshow]]
        pts = np.array(pts)
        ax.plot(pts[:, 0], pts[:, 1], "-o", color=C["ink"], lw=2.5, ms=7)
    ax.plot([shared[0]], [shared[1]], "o", color=C["ink"], ms=10)
    tx = fig.add_axes([0.63, 0.17, 0.35, 0.68]); tx.axis("off")
    lines = [(1, "1. Every worker gets a copy\n    of the shared model."),
             (2, f"2. Each takes {DL['inner_steps']} ordinary steps\n    on its own text."),
             (3, "3. Different text, so the\n    copies drift apart."),
             (4, "4. Each sends back how far\n    its copy moved."),
             (5, "5. Average the moves, add a little\n    momentum, update the shared model."),
             (6, "6. Repeat, round after round.")]
    y = 0.98
    for kk, s in lines:
        if c.k >= kk:
            tx.text(0, y, s, fontsize=14, va="top", alpha=c.prog(kk, 1.0), color=C["ink"] if kk != c.k else C["accent"])
        y -= 0.165


def s_count(fig, c):
    tx = fig.add_axes([0.04, 0.17, 0.92, 0.68]); tx.axis("off")
    if c.k >= 0:
        p = c.prog(0, 1.0)
        tx.text(0.02, 0.92, f"one round:  {DL['workers']} workers × {DL['inner_steps']} steps × {DL['tokens_per_update']:,} tokens  =  {DL['tokens_per_round'] / 1e6:.2f} million tokens",
                fontsize=17, va="top", alpha=p)
    if c.k >= 1:
        tx.text(0.02, 0.82, f"{DL['rounds']} rounds × {DL['tokens_per_round'] / 1e6:.2f}M  ≈  360 million tokens — the same amount of text as before",
                fontsize=17, va="top", alpha=c.prog(1, 1.0))
    if c.k >= 2:
        bx = fig.add_axes([0.26, 0.22, 0.66, 0.38])
        q = c.prog(2, 2.0)
        vals = [STEPS_LOCAL, STEPS_WORKER, DL["rounds"]]
        lbl = ["ordinary training:\nsteps in a row", "DiLoCo: steps\nper worker", "DiLoCo: updates to\nthe shared model"]
        cols = [C["accent2"], C["accent"], C["ink"]]
        shown = [vals[0] * q, vals[1] * (c.prog(3, 1.5) if c.k >= 3 else 0), vals[2] * (c.prog(4, 1.5) if c.k >= 4 else 0)]
        bx.barh(range(3)[::-1], shown, color=cols)
        for i, (v, s) in enumerate(zip(vals, shown)):
            if s > 0.9 * v:
                bx.text(v + 300, 2 - i, f"{v:,}", va="center", fontsize=15, weight="bold")
        bx.set_yticks(range(3)[::-1], lbl, fontsize=13)
        bx.set_xlim(0, 25000); bx.set_xticks([])
        bx.spines[["top", "right", "bottom"]].set_visible(False)


def s_results(fig, c):
    ax = fig.add_axes([0.07, 0.25, 0.40, 0.55])
    x1 = np.array(LOCAL["tokens"]) / 1e6; x2 = np.array(T2["tokens"]) / 1e6
    ax.plot(x1, LOCAL["loss"]["cosmopedia"], color=C["accent2"], lw=3, label="ordinary training")
    ax.plot(x2, T2["loss"]["cosmopedia"], color=C["muted"], lw=3, label="DiLoCo")
    ax.set_ylim(2.8, 6.0); ax.set_xlabel("training tokens (millions)"); ax.set_title("loss on textbook-style text (lower is better)", fontsize=13)
    ax.legend(frameon=False, fontsize=12); ax.spines[["top", "right"]].set_visible(False)
    if c.k in (1, 2):
        ax.plot([x1[1], x2[1]], [LOCAL["loss"]["cosmopedia"][1], T2["loss"]["cosmopedia"][1]], "o", color=C["bad"], ms=10, alpha=c.prog(1, 1.0))
    if c.k >= 3:
        bx = fig.add_axes([0.56, 0.25, 0.40, 0.55])
        q = c.prog(3, 1.0)
        bx.plot(x1, LOCAL["order_gain"]["prose"], color=C["accent2"], lw=3, alpha=q)
        bx.plot(x2, T2["order_gain"]["prose"], color=C["muted"], lw=3, alpha=q)
        bx.axhline(0.3, color=C["muted"], ls=":", lw=1)
        bx.set_ylim(-0.05, 1.6); bx.set_xlabel("training tokens (millions)"); bx.set_title("copying score on prose", fontsize=13)
        bx.spines[["top", "right"]].set_visible(False)


def s_reason(fig, c):
    ax = blank_ax(fig)
    tag(ax, "illustration · a likely reason, not yet tested")
    p1 = c.prog(1, 1.5)
    ax.text(0.02, 0.92, f"Ordinary training: {STEPS_LOCAL:,} steps, each starting where the last ended", fontsize=16, alpha=p1)
    n = int(lerp(2, 140, p1))
    xs = np.linspace(0.03, 0.97, 140)[:n]
    ys = 0.80 + 0.03 * np.sin(np.linspace(0, 9, 140))[:n]
    ax.plot(xs, ys, "-", color=C["accent2"], lw=1.5, alpha=p1)
    ax.plot(xs, ys, "o", color=C["accent2"], ms=2.5, alpha=p1)
    if c.k >= 2:
        p2 = c.prog(2, 1.5)
        ax.text(0.02, 0.62, f"DiLoCo: {DL['rounds']} shared updates, each the average of {DL['workers']} workers' {DL['inner_steps']} steps",
                fontsize=16, alpha=p2)
        rng = np.random.default_rng(3)
        m = int(lerp(1, 12, p2))
        for i in range(m):
            x0 = 0.05 + i * 0.075
            for w in range(8):
                ang = rng.normal(0, 0.9)
                ax.plot([x0, x0 + 0.05 * np.cos(ang)], [0.45, 0.45 + 0.05 * np.sin(ang)], color=C["accent"], lw=1, alpha=0.6 * p2)
            ax.annotate("", xy=(x0 + 0.06, 0.45), xytext=(x0, 0.45), arrowprops=dict(arrowstyle="-|>", color=C["ink"], lw=2, alpha=p2))
        ax.text(0.05, 0.33, "workers point in different directions; the average move is shorter", fontsize=13, color=C["muted"], alpha=p2)
    if c.k >= 3:
        ax.text(0.02, 0.15, f"Steps in a row per worker:  DiLoCo {STEPS_WORKER:,}   ·   ordinary training {STEPS_LOCAL:,}",
                fontsize=17, color=C["accent"], weight="bold", alpha=c.prog(3, 1.0))


def s_caveat(fig, c):
    tx = fig.add_axes([0.04, 0.17, 0.92, 0.68]); tx.axis("off")
    items = [(1, "1. Training method", "DiLoCo with 8 workers  vs  ordinary training on one machine"),
             (2, "2. Step-size schedule", "DiLoCo run: steps shrank gradually over training  ·  new runs: constant step size"),
             (3, "3. The text itself", "the same sources in the same mix, but prepared separately and seen in a different order")]
    if c.k >= 0:
        tx.text(0.02, 0.95, "Three things differed between the runs, not one:", fontsize=19, weight="bold", va="top", alpha=c.prog(0, 1.0))
    for j, (k, h, b) in enumerate(items):
        if c.k >= k:
            y = 0.78 - j * 0.2
            tx.text(0.04, y, h, fontsize=18, weight="bold", color=C["accent"], va="top", alpha=c.prog(k, 1.0))
            tx.text(0.04, y - 0.07, b, fontsize=15, va="top", alpha=c.prog(k, 1.0))
    if c.k >= 4:
        tx.text(0.02, 0.10, "We can't yet say how much each one mattered.", fontsize=17, color=C["accent2"], alpha=c.prog(4, 1.0))


def s_lesson(fig, c):
    ax = blank_ax(fig)
    if c.k >= 1:
        ax.text(0.5, 0.80, "“The model learns to copy after N tokens”", ha="center", fontsize=24, style="italic", color=C["muted"], alpha=c.prog(1, 1.0))
    if c.k >= 2:
        p = c.prog(2, 1.0)
        ax.text(0.30, 0.52, "≈36M", ha="center", fontsize=44, weight="bold", color=C["accent2"], alpha=p)
        ax.text(0.30, 0.42, "one training setup", ha="center", fontsize=15, color=C["muted"], alpha=p)
        ax.text(0.70, 0.52, "≈229M", ha="center", fontsize=44, weight="bold", color=C["muted"], alpha=p)
        ax.text(0.70, 0.42, "another, same model and text", ha="center", fontsize=15, color=C["muted"], alpha=p)
    if c.k >= 3:
        ax.text(0.5, 0.20, "When a skill appears depends on how a model is trained,\nnot only on the model and its data.", ha="center",
                fontsize=19, color=C["accent"], alpha=c.prog(3, 1.0))


def s_summary(fig, c):
    ax = blank_ax(fig)
    pts = ["Training: many small steps downhill on the loss.",
           "Ordinary training: one machine, about 22,000 steps in a row.",
           "DiLoCo: 8 workers train separately, then average their moves.\n55 rounds, 2,750 steps per worker.",
           "Here, ordinary training learned faster and started copying about 6× sooner.",
           "Three things differed at once, so the exact cause is still open."]
    for i, s in enumerate(pts):
        if c.k >= i:
            ax.text(0.04, 0.88 - i * 0.17, "•  " + s, fontsize=18, va="top", alpha=c.prog(i, 1.0))


SCENES = [
    Scene("Introduction", [
        "In the last video, two sets of runs of the same model, on the same mix of text, learned to copy at very different times.",
        "The new runs passed our copying threshold after about thirty six million tokens. Our earlier cloud run needed about two hundred and twenty nine million.",
        "In this video, we look at what was different: the way the model was trained.",
    ], s_intro),
    Scene("What training means", [
        "First, what does training actually mean?",
        "A model is a huge collection of numbers, called weights. Ours has twenty four million of them. At the start, they are random, so the model's guesses are terrible.",
        "We measure how bad the guesses are with a single number, called the loss. Lower is better. You can picture all possible settings of the weights as a landscape, where height is the loss, and the goal is to get as low as possible.",
        "Training repeats one simple step. Show the model a batch of text, work out which direction is downhill for every weight, and take a small step that way.",
        "Then do it again, many thousands of times. This picture is only an illustration: the real landscape has twenty four million directions, not two.",
    ], s_training),
    Scene("Ordinary training", [
        "The simplest way to train is on a single machine.",
        "For our new runs, one graphics card processed a batch of about sixteen thousand tokens at each step.",
        "To get through three hundred and sixty million tokens of text, it took about twenty two thousand steps, one after another.",
        "Each step starts exactly where the previous one ended, so every step builds on all the steps before it.",
    ], s_ordinary),
    Scene("Why our cloud run was different", [
        "Our earlier run was trained differently, because of the computers we had.",
        "We had eight cheap cloud machines with ordinary processors, and no graphics cards.",
        "The usual way to split training across machines needs them to share their results after every single step. Over slow network links, the machines would spend most of their time waiting.",
        "So we used a method called DiLoCo, which stands for distributed low communication training. It is designed for exactly this situation: share rarely, and train separately in between.",
    ], s_why),
    Scene("How DiLoCo works", [
        "DiLoCo works in rounds.",
        "At the start of each round, all eight workers receive a copy of the same shared model.",
        "Each worker then trains its own copy on its own share of the text, taking fifty ordinary steps, without talking to anyone.",
        "Because each worker sees different text, the eight copies drift apart a little.",
        "At the end of the round, each worker sends back how far its copy moved.",
        "A coordinator averages these eight moves into a single move, and applies it to the shared model. It also adds a little momentum, which means it keeps part of the direction from earlier rounds, like a rolling ball.",
        "Then the next round starts from the new shared model, and the whole process repeats.",
    ], s_how),
    Scene("Counting the steps", [
        "Let's count. One round covers eight workers, times fifty steps, times about sixteen thousand tokens, which is about six and a half million tokens.",
        "Fifty five rounds add up to the same three hundred and sixty million tokens as ordinary training.",
        "But look at the number of steps. Ordinary training took about twenty two thousand steps in a row.",
        "Each DiLoCo worker took only two thousand seven hundred and fifty steps over the whole run.",
        "And the shared model itself was updated just fifty five times.",
    ], s_count),
    Scene("How the two compared", [
        "So how did the two methods compare? On the left is the loss on textbook-style text, over the course of training.",
        "After about thirty million tokens, ordinary training had already reached a loss of about three point nine, while the DiLoCo run was still at about five point five.",
        "By the end, ordinary training was at about three point zero, and DiLoCo at about three point two five. Ordinary training was ahead the whole way.",
        "On the right is our copying score. Ordinary training starts copying almost straight away, while the DiLoCo run only gets going after about one hundred and thirty million tokens.",
    ], s_results),
    Scene("A likely reason", [
        "Why would DiLoCo be so much slower here? We have a likely explanation, though we have not tested it directly.",
        "Learning builds step on step. Each step improves on where the previous one left off.",
        "When eight workers each take fifty steps and their moves are averaged, the result behaves more like one careful step in an averaged direction than like eight times as many steps.",
        "So the DiLoCo run had far fewer steps in a row to build on: two thousand seven hundred and fifty per worker, against twenty two thousand for ordinary training.",
    ], s_reason),
    Scene("An honest caveat", [
        "But we have to be careful, because three things differed between these runs, not just one.",
        "The first is the training method itself: DiLoCo with eight workers, against ordinary training on one machine.",
        "The second is the step size. The DiLoCo run made its steps gradually smaller over training, while the new runs kept the step size constant.",
        "The third is the text itself. Both used the same sources in the same mix, but prepared separately, so the model saw them in a different order.",
        "So we cannot yet say how much each of these mattered. Separating them would take more runs, each changing just one thing at a time.",
    ], s_caveat),
    Scene("The broader lesson", [
        "There is a broader lesson here, for anyone who studies how abilities appear during training.",
        "It is tempting to say that a model learns to copy after a certain amount of text.",
        "But the same model, reading the same mix of text, started copying after about thirty six million tokens in one setup, and about two hundred and twenty nine million in another.",
        "So when a skill appears depends on how the model is trained, not only on the model and the data it reads.",
    ], s_lesson),
    Scene("Summary", [
        "To sum up. Training means taking many small steps downhill on the loss.",
        "Ordinary training on one machine took about twenty two thousand steps in a row.",
        "DiLoCo lets slow-connected machines train together, by training separately and averaging their moves every fifty steps.",
        "In our runs, ordinary training learned faster, and started copying about six times sooner.",
        "But three things differed at once, so the exact cause is still an open question.",
    ], s_summary),
]

if __name__ == "__main__":
    build("diloco", SERIES, SCENES, poster_at=8.0)
