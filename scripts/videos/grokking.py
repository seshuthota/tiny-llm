"""Explainer video 4: "Watching grokking happen" (site §7).

    PYTHONPATH=. .venv-gpu/bin/python scripts/videos/grokking.py

Numbers come from scripts/videos/data/grok.json (scripts/videos/grok_data.py), which reads the
Track 3 mod-97 run (REPORT.md §3.2). The grid of training cells and the clock face are
illustrations; the accuracy curves, frequency spectra, embedding circles and ablations are real.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import C, Scene, blank_ax, build, lerp, pct, tag  # noqa: E402

D = json.load(open(Path(__file__).resolve().parent / "data/grok.json"))
SERIES = "Explainer · Watching grokking happen"
P = D["p"]
MET = D["metrics"]
ST = np.array([m["step"] for m in MET]); TR = np.array([m["train_acc"] for m in MET]); VA = np.array([m["val_acc"] for m in MET])
CIRC = D["circles"]
SPEC = D["spectrum_trajectory"]
AB = D["ablation"]
K = D["k_main"]
TOP5 = D["top5_freqs"]


def s_intro(fig, c):
    ax = blank_ax(fig)
    ax.text(0.5, 0.66, "Watching grokking happen", ha="center", fontsize=38, weight="bold")
    ax.text(0.5, 0.52, "How a small model goes from memorising answers to understanding a rule", ha="center", fontsize=19, color=C["muted"])


def s_memorise(fig, c):
    ax = blank_ax(fig); tag(ax)
    p1 = c.prog(1, 1.0)
    ax.text(0.25, 0.86, "Student A: memorises answers", ha="center", fontsize=18, weight="bold", color=C["accent2"], alpha=p1)
    ax.text(0.75, 0.86, "Student B: learns the method", ha="center", fontsize=18, weight="bold", color=C["accent"], alpha=c.prog(2, 1.0))
    if c.k >= 3:
        q = c.prog(3, 1.0)
        ax.text(0.5, 0.62, "Practice questions", ha="center", fontsize=15, color=C["muted"], alpha=q)
        ax.text(0.25, 0.52, "100%", ha="center", fontsize=34, weight="bold", color=C["accent2"], alpha=q)
        ax.text(0.75, 0.52, "100%", ha="center", fontsize=34, weight="bold", color=C["accent"], alpha=q)
    if c.k >= 4:
        q = c.prog(4, 1.0)
        ax.text(0.5, 0.33, "New questions", ha="center", fontsize=15, color=C["muted"], alpha=q)
        ax.text(0.25, 0.22, "fails", ha="center", fontsize=30, weight="bold", color=C["bad"], alpha=q)
        ax.text(0.75, 0.22, "100%", ha="center", fontsize=34, weight="bold", color=C["accent"], alpha=q)


def clock(ax, cx, cy, r, n=12, hand_from=None, hand_to=None, alpha=1.0, labels=True):
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(cx + r * np.cos(t), cy + r * np.sin(t), color=C["ink"], lw=2, alpha=alpha)
    for i in range(n):
        ang = np.pi / 2 - 2 * np.pi * i / n
        if labels:
            ax.text(cx + 0.82 * r * np.cos(ang), cy + 0.82 * r * np.sin(ang), str(i if i else n), ha="center", va="center", fontsize=13, alpha=alpha)
    for h, col in ((hand_from, C["muted"]), (hand_to, C["accent2"])):
        if h is not None:
            ang = np.pi / 2 - 2 * np.pi * h / n
            ax.annotate("", xy=(cx + 0.6 * r * np.cos(ang), cy + 0.6 * r * np.sin(ang)), xytext=(cx, cy),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=3, alpha=alpha))


def s_task(fig, c):
    ax = fig.add_axes([0.04, 0.17, 0.92, 0.68]); ax.set_xlim(0, 1.6); ax.set_ylim(0, 1); ax.axis("off"); ax.set_aspect("equal")
    p = c.prog(1, 1.0)
    clock(ax, 0.32, 0.52, 0.30, hand_from=9, hand_to=(2 if c.k >= 2 else None), alpha=max(p, 0.001))
    if c.k >= 1:
        ax.text(0.32, 0.12, "9 o'clock + 5 hours = 2 o'clock", ha="center", fontsize=16, alpha=p)
    if c.k >= 3:
        q = c.prog(3, 1.0)
        ax.text(0.80, 0.78, f"Our task: the same idea with {P} positions", fontsize=18, weight="bold", alpha=q)
        ax.text(0.80, 0.64, "45 + 71 = 116", fontsize=22, family="DejaVu Sans Mono", alpha=q)
    if c.k >= 4:
        q = c.prog(4, 1.0)
        ax.text(0.80, 0.52, f"116 is past {P}, so wrap around:", fontsize=16, color=C["muted"], alpha=q)
        ax.text(0.80, 0.40, f"116 − {P} = 19", fontsize=22, family="DejaVu Sans Mono", color=C["accent2"], alpha=q)
    if c.k >= 5:
        ax.text(0.80, 0.22, "The model sees “45 + 71 =”\nand must answer “19”.", fontsize=16, alpha=c.prog(5, 1.0), va="top")


def s_split(fig, c):
    ax = fig.add_axes([0.05, 0.18, 0.40, 0.66])
    rng = np.random.default_rng(0)
    mask = rng.random((P, P)) < D["train_frac"]
    p = c.prog(2, 1.5)
    img = np.ones((P, P, 3)) * np.array(plt.matplotlib.colors.to_rgb(C["line"]))
    if c.k >= 2:
        col = np.array(plt.matplotlib.colors.to_rgb(C["accent"]))
        img[mask] = img[mask] * (1 - p) + col * p
    ax.imshow(img, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("second number (0–96)", fontsize=12); ax.set_ylabel("first number (0–96)", fontsize=12)
    tag(ax, "which cells: illustration", y=1.06)
    tx = fig.add_axes([0.50, 0.18, 0.46, 0.66]); tx.axis("off")
    if c.k >= 1:
        tx.text(0, 0.92, f"{P} × {P} = {D['n_pairs']:,} possible questions", fontsize=18, va="top", alpha=c.prog(1, 1.0))
    if c.k >= 2:
        tx.text(0, 0.76, f"Training: {D['n_train']:,} of them ({pct(D['train_frac'])})", fontsize=18, va="top", color=C["accent"], alpha=p)
        tx.text(0, 0.66, f"Test: the other {D['n_pairs'] - D['n_train']:,}, never shown", fontsize=18, va="top", color=C["muted"], alpha=p)
    if c.k >= 3:
        m = D["model"]
        tx.text(0, 0.42, f"A tiny model: {m['n_layer']} layers, {m['n_head']} heads,\neach number stored as a list of {m['d_model']} values", fontsize=16, va="top", alpha=c.prog(3, 1.0))


def acc_axes(fig, upto, rect=(0.08, 0.24, 0.62, 0.56), xmax=3000, show_val=True):
    bx = fig.add_axes(rect)
    m = ST <= upto
    bx.plot(ST[m], TR[m], color=C["accent2"], lw=3, label="practice questions (training)")
    if show_val:
        bx.plot(ST[m], VA[m], color=C["accent"], lw=3, label="new questions (test)")
    bx.set_xlim(0, xmax); bx.set_ylim(-0.02, 1.05)
    bx.set_xlabel("training step"); bx.set_ylabel("accuracy")
    bx.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    bx.legend(frameon=False, fontsize=12, loc="lower right")
    bx.spines[["top", "right"]].set_visible(False)
    return bx


def at(step, arr):
    return float(arr[list(ST).index(step)])


def s_memorised(fig, c):
    upto = lerp(0, 400, c.span(1, 2))
    acc_axes(fig, max(upto, 1))
    tx = fig.add_axes([0.73, 0.24, 0.25, 0.56]); tx.axis("off")
    if c.k >= 2:
        tx.text(0, 0.9, f"Step 200:\npractice {pct(at(200, TR))}\nnew {pct(at(200, VA))}", fontsize=17, va="top", alpha=c.prog(2, 1.0))
    if c.k >= 3:
        tx.text(0, 0.45, "It has memorised\nthe practice set.", fontsize=17, va="top", color=C["accent2"], alpha=c.prog(3, 1.0))


def s_grok(fig, c):
    upto = 400 if c.k < 1 else lerp(400, 3000, c.span(1, 3))
    bx = acc_axes(fig, upto)
    if c.k >= 2:
        bx.axvspan(600, 1000, color=C["accent"], alpha=0.08 * c.prog(2, 1.0))
    tx = fig.add_axes([0.73, 0.24, 0.25, 0.56]); tx.axis("off")
    if c.k >= 2:
        tx.text(0, 0.9, f"Step 800: new {pct(at(800, VA))}\nStep 1,000: new {100 * at(1000, VA):.1f}%\nStep 1,400: new {pct(at(1400, VA))}", fontsize=16, va="top", alpha=c.prog(2, 1.0))
    if c.k >= 4:
        tx.text(0, 0.45, "It now answers\nquestions it has\nnever seen.", fontsize=17, va="top", color=C["accent"], alpha=c.prog(4, 1.0))


def circle_plot(ax, ci, labels=False, alpha=1.0):
    x, y = np.array(ci["x"]), np.array(ci["y"])
    ax.scatter(x, y, s=22, color=C["accent"], alpha=alpha, edgecolor="white", lw=0.4)
    if labels:
        for n in range(4):
            ax.scatter([x[n]], [y[n]], s=80, color=C["accent2"], zorder=3)
            ax.annotate(str(n), (x[n], y[n]), xytext=(6, 6), textcoords="offset points", fontsize=14, weight="bold", color=C["accent2"])
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(C["line"])


def s_inside(fig, c):
    if c.k < 3:
        ax = blank_ax(fig)
        if c.k >= 1:
            ax.text(0.04, 0.85, "Each number is stored as a list of 128 values:", fontsize=18, alpha=c.prog(1, 1.0))
            ax.text(0.04, 0.72, "45  →  [ 0.31, −1.20, 0.07, 0.88, … 128 values ]", fontsize=18, family="DejaVu Sans Mono", alpha=c.prog(1, 1.0), color=C["accent"])
            tag(ax, "values: illustration")
        if c.k >= 2:
            ax.text(0.04, 0.50, "We can look for patterns in how the 97 numbers are arranged.", fontsize=18, alpha=c.prog(2, 1.0))
        return
    # the circle forms: step through checkpoints over sentences 3..
    i = int(round(lerp(0, len(CIRC) - 1, c.span(3, 4))))
    ax = fig.add_axes([0.08, 0.18, 0.40, 0.60])
    circle_plot(ax, CIRC[i])
    ax.set_title(f"step {CIRC[i]['step']:,}", fontsize=16, color=C["accent"], weight="bold")
    tx = fig.add_axes([0.54, 0.18, 0.42, 0.66]); tx.axis("off")
    tx.text(0, 0.92, f"All 97 numbers, seen from the angle\nthat matches “11 turns per 97”", fontsize=15, va="top", color=C["muted"])
    bx = fig.add_axes([0.56, 0.24, 0.38, 0.32])
    bx.plot(ST, VA, color=C["line"], lw=2); bx.plot(ST[ST <= CIRC[i]["step"]], VA[ST <= CIRC[i]["step"]], color=C["accent"], lw=3)
    bx.set_xlim(0, 10000); bx.set_ylim(-0.02, 1.05); bx.set_title("accuracy on new questions", fontsize=12)
    bx.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0)); bx.set_xlabel("training step", fontsize=11)
    bx.spines[["top", "right"]].set_visible(False)


def s_why_circle(fig, c):
    ax = fig.add_axes([0.06, 0.18, 0.40, 0.66])
    circle_plot(ax, CIRC[-1], labels=c.k >= 1)
    tx = fig.add_axes([0.52, 0.18, 0.44, 0.66]); tx.axis("off")
    if c.k >= 1:
        tx.text(0, 0.92, f"0 → 1 → 2 → 3: each step of +1\nturns by the same angle ({K}/97 of a turn)", fontsize=16, va="top", alpha=c.prog(1, 1.0))
    if c.k >= 2:
        tx.text(0, 0.66, "Adding numbers = adding angles:\nturn by a, then turn by b", fontsize=16, va="top", alpha=c.prog(2, 1.0))
    if c.k >= 3:
        tx.text(0, 0.42, "Going past 97 just means going\nround the circle again.\nThe wrap-around is automatic.", fontsize=16, va="top", color=C["accent"], alpha=c.prog(3, 1.0))


def s_spectrum(fig, c):
    i = 0 if c.k < 2 else int(round(lerp(0, len(SPEC) - 1, c.span(2, 3))))
    bx = fig.add_axes([0.08, 0.24, 0.60, 0.54])
    sp = np.array(SPEC[i]["spectrum"])
    ks = np.arange(1, len(sp) + 1)
    cols = [C["accent2"] if k in TOP5 else C["accent"] for k in ks]
    bx.bar(ks, sp, color=cols)
    bx.set_ylim(0, 0.16); bx.set_xlabel("frequency: turns around the circle per 97 numbers")
    bx.set_ylabel("share of the embedding"); bx.set_title(f"step {SPEC[i]['step']:,}", fontsize=15, color=C["accent"], weight="bold")
    bx.spines[["top", "right"]].set_visible(False)
    tx = fig.add_axes([0.72, 0.24, 0.26, 0.54]); tx.axis("off")
    if c.k >= 3:
        tx.text(0, 0.9, "Five frequencies win:\n" + ", ".join(map(str, sorted(TOP5))), fontsize=16, va="top", color=C["accent2"], alpha=c.prog(3, 1.0))
    if c.k >= 4:
        f0 = MET[0]["fourier_top5_frac"]; fe = MET[-1]["fourier_top5_frac"]
        tx.text(0, 0.55, f"Their share:\n{pct(f0)} at the start\n{pct(fe)} at the end", fontsize=16, va="top", alpha=c.prog(4, 1.0))


def s_ablate(fig, c):
    tx = fig.add_axes([0.04, 0.17, 0.92, 0.68]); tx.axis("off")
    if c.k < 1:
        return
    a5 = AB["top5_input_only"]; a8 = AB["key80_input_only"]
    bars = [("all frequencies", AB["baseline_val_acc"], C["accent"], 1),
            ("remove the 5 main\nfrequencies", a5["remove_key_val_acc"], C["bad"], 2),
            ("remove 5 random\nfrequencies", a5["remove_random_val_acc_mean"], C["muted"], 3),
            ("keep only 8 key\nfrequencies (of 48)", a8["keep_only_key_val_acc"], C["good"], 4)]
    bx = fig.add_axes([0.12, 0.24, 0.76, 0.52])
    for j, (lbl, v, col, k) in enumerate(bars):
        q = c.prog(k, 1.2) if c.k >= k else 0
        bx.bar(j, v * q, color=col, width=0.6)
        if q > 0.9:
            bx.text(j, v + 0.02, f"{100 * v:.1f}%", ha="center", fontsize=15, weight="bold")
    bx.set_xticks(range(4), [b[0] for b in bars], fontsize=12)
    bx.set_ylim(0, 1.12); bx.set_title("accuracy on new questions after editing the embeddings", fontsize=13)
    bx.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    bx.spines[["top", "right"]].set_visible(False)


def s_why_sudden(fig, c):
    bx = acc_axes(fig, 3000, rect=(0.08, 0.24, 0.55, 0.56))
    b2 = bx.twinx()
    f = np.array([m["fourier_top5_frac"] for m in MET])
    q = c.prog(2, 1.5)
    b2.plot(ST, f, color=C["good"], lw=2.5, ls="--", alpha=q)
    b2.set_ylim(0, 0.8); b2.set_ylabel("share of the 5 main frequencies", color=C["good"])
    b2.spines[["top"]].set_visible(False)
    tx = fig.add_axes([0.70, 0.24, 0.28, 0.56]); tx.axis("off")
    if c.k >= 2:
        tx.text(0, 0.92, f"Circle structure grows\nduring memorisation:\n{pct(at(200, f))} at step 200\n{pct(at(800, f))} at step 800", fontsize=15, va="top", color=C["good"], alpha=q)
    if c.k >= 4:
        tx.text(0, 0.42, f"A strong pull towards small\nweights (weight decay = {D['weight_decay']:g})\nfavours the simpler rule.", fontsize=15, va="top", alpha=c.prog(4, 1.0))


def s_summary(fig, c):
    ax = blank_ax(fig)
    pts = ["Task: clock arithmetic with 97 positions; the model sees only 35% of questions.",
           "By step 200 it has memorised them, but fails on new ones.",
           "Between steps 600 and 1,000 it suddenly gets new questions right: grokking.",
           "Inside, the numbers arrange themselves on circles; adding = turning.",
           "Remove 5 of 48 frequencies and it fails; keep just 8 and it still works."]
    for i, s in enumerate(pts):
        if c.k >= i:
            ax.text(0.04, 0.88 - i * 0.17, "•  " + s, fontsize=18, va="top", alpha=c.prog(i, 1.0))


SCENES = [
    Scene("Introduction", [
        "Sometimes a model that seems to have only memorised its training examples suddenly starts to understand the rule behind them.",
        "Researchers call this grokking. In this video, we watch it happen in a tiny model that we trained, and we look inside to see what changed.",
    ], s_intro),
    Scene("Memorising versus understanding", [
        "Imagine two students preparing for a maths test.",
        "Student A memorises the answers to every practice question.",
        "Student B learns the method for solving them.",
        "On the practice questions, both get everything right. You cannot tell them apart.",
        "But on new questions, student A fails, while student B still gets them right. New questions are the real test of understanding.",
    ], s_memorise),
    Scene("The task: clock arithmetic", [
        "Our model's task is a kind of arithmetic that you already know from clocks.",
        "If it is nine o'clock and you add five hours, you do not get fourteen o'clock. You go round the clock face, and land on two o'clock.",
        "When you pass twelve, you wrap around and start again.",
        "Our task works the same way, but with ninety seven positions instead of twelve. For example, forty five plus seventy one is one hundred and sixteen.",
        "That is past ninety seven, so we wrap around: one hundred and sixteen minus ninety seven is nineteen.",
        "The model is shown forty five plus seventy one, and has to answer nineteen.",
    ], s_task),
    Scene("Practice questions and new questions", [
        "How many questions are there?",
        "Each of the two numbers can be anything from zero to ninety six, so there are ninety seven times ninety seven, which is nine thousand four hundred and nine possible questions.",
        "We show the model only thirty five percent of them during training. The other sixty five percent are kept hidden, and used as new questions to test it.",
        "The model is tiny: just two layers. Each number is stored inside it as a list of one hundred and twenty eight values, which the model learns.",
    ], s_split),
    Scene("First, it memorises", [
        "Here is what happens during training. The orange line is accuracy on the practice questions, and the blue line is accuracy on the new questions.",
        "Very quickly, by step two hundred, the model gets every practice question right.",
        "But on new questions, it gets only about a quarter right. Like student A, it has memorised the practice set without learning the rule.",
        "If we stopped training here, we would conclude that the model cannot learn clock arithmetic.",
    ], s_memorised),
    Scene("Then, suddenly, it understands", [
        "But we kept training.",
        "There is a brief wobble around step six hundred. Then something remarkable happens.",
        "Between step six hundred and step one thousand, accuracy on new questions shoots up to almost one hundred percent.",
        "By step one thousand four hundred, the model answers every one of the new questions correctly.",
        "Without seeing a single extra example, it now answers questions it has never seen. That sudden jump is grokking.",
    ], s_grok),
    Scene("Looking inside: numbers on a circle", [
        "So what changed inside the model?",
        "Remember that each number is stored as a list of one hundred and twenty eight values.",
        "We can look for patterns in how the ninety seven numbers are arranged relative to each other.",
        "Here are all ninety seven numbers, at each saved stage of training, viewed from one particular angle that we will explain in a moment. At the start, they are a random cloud.",
        "By step one thousand, exactly when accuracy jumps, the numbers have arranged themselves into a circle.",
        "And the circle stays for the rest of training. The model has built itself a clock face.",
        "The small chart shows two brief dips later on, around steps three thousand four hundred and six thousand four hundred.",
        "Accuracy on the practice questions dips at the same moments, so these are short bursts of unstable training. The model recovers within a few hundred steps.",
    ], s_inside),
    Scene("Why a circle helps", [
        "Why would a circle help with clock arithmetic?",
        "Look at the numbers zero, one, two and three. Each step of plus one moves the same distance around the circle. In this view, every plus one is a turn of eleven ninety-sevenths of the way round.",
        "That means adding two numbers is the same as adding two turns: turn by the first number, then turn by the second.",
        "And going past ninety seven simply means going round the circle again. The wrap-around comes for free.",
    ], s_why_circle),
    Scene("Clock speeds", [
        "In fact, the model does not use just one circle. It uses several, each turning at a different speed.",
        "A speed of one means going round once over all ninety seven numbers. A speed of eleven means going round eleven times. We call these speeds frequencies.",
        "Here is how much of the numbers' storage is taken up by each frequency, over training. At the start, it is spread evenly, with no pattern.",
        "As training goes on, five frequencies take over: eleven, eighteen, nineteen, twenty two, and thirty six.",
        "Together, these five frequencies go from about twelve percent of the storage at the start, to about sixty percent by the end.",
    ], s_spectrum),
    Scene("Proof: remove the circles", [
        "Is the model really using these circles? We can test it directly, by editing the stored numbers.",
        "With everything intact, the model answers all of the new questions correctly.",
        "If we remove just the five main frequencies from how the numbers are stored, accuracy collapses to under two percent, which is about the same as guessing.",
        "If instead we remove five random frequencies, nothing changes at all.",
        "And if we remove everything except eight key frequencies, out of forty eight, the model still gets almost every new question right. Those few circles are the solution.",
    ], s_ablate),
    Scene("Why so sudden?", [
        "Why does the understanding appear so suddenly, after memorising first?",
        "We do not fully know, but our data gives a clue.",
        "The dashed green line shows how much of the storage the five main frequencies take up.",
        "It was already growing during the memorisation phase, from about twenty one percent at step two hundred to about thirty one percent at step eight hundred, before accuracy on new questions jumped.",
        "During training we also applied a strong pull towards keeping the model's values small, called weight decay. Researchers think this pull gradually favours the compact, general rule over a bulky memorised list, until the rule takes over.",
    ], s_why_sudden),
    Scene("Summary", [
        "To sum up. We trained a tiny model on clock arithmetic with ninety seven positions, showing it only thirty five percent of the questions.",
        "By step two hundred, it had memorised them, but it failed on new questions.",
        "Then, between steps six hundred and one thousand, it suddenly started getting new questions right. That is grokking.",
        "Inside, the numbers arranged themselves on circles, so that adding numbers became turning around a clock face.",
        "And removing just five of forty eight frequencies breaks it, while keeping only eight is enough to make it work.",
    ], s_summary),
]

if __name__ == "__main__":
    build("grokking", SERIES, SCENES, poster_at=8.0)
