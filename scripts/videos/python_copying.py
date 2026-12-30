"""Explainer video 2: "Does code teach a model to copy?" (site §11).

    PYTHONPATH=. .venv-gpu/bin/python scripts/videos/python_copying.py

Numbers come from scripts/videos/data/extension.json (scripts/videos/extension_data.py),
which reads results/extension/ (REPORT.md §6.1).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import C, Scene, blank_ax, build, code_box, lerp, pct, tag, token_row  # noqa: E402

D = json.load(open(Path(__file__).resolve().parent / "data/extension.json"))
SERIES = "Explainer · Does code teach a model to copy?"
R = D["runs"]
ORDER = ["local-24m-py20-s42", "local-24m-py20-s43", "local-24m-py0-s42", "local-24m-py0-s43"]
LBL = {"local-24m-py20-s42": "20% Python, run 1", "local-24m-py20-s43": "20% Python, run 2",
       "local-24m-py0-s42": "no Python, run 1", "local-24m-py0-s43": "no Python, run 2"}
COL = lambda r: C["accent"] if R[r]["arm"] == "py20" else C["accent2"]
LS = lambda r: "-" if r.endswith("s42") else "--"
M = lambda x: f"{x / 1e6:.1f}M"


def s_intro(fig, c):
    ax = blank_ax(fig)
    ax.text(0.5, 0.66, "Does code teach a model to copy?", ha="center", fontsize=38, weight="bold")
    ax.text(0.5, 0.52, "An experiment with and without Python in the training text", ha="center", fontsize=19, color=C["muted"])
    if c.k >= 2:
        p = c.prog(2, 1.5)
        for i, (t, col) in enumerate([("textbook-style text", C["ink"]), ("web pages", C["ink"]), ("Python code", C["accent"])]):
            ax.text(0.27 + i * 0.23, 0.30, t, ha="center", fontsize=17, color=col, alpha=p,
                    bbox=dict(boxstyle="round,pad=0.5", fc=C["panel"], ec=C["line"], alpha=p))


def s_guess(fig, c):
    ax = blank_ax(fig)
    tag(ax, "example written for this video")
    code = ["total = 0", "for price in items:", "    total = total + price", "return total"]
    p = c.prog(1, 1.0)
    texts = [ax.text(0.06, 0.82 - i * 0.11, line, fontsize=22, family="DejaVu Sans Mono", alpha=p) for i, line in enumerate(code)]
    bb = texts[2].get_window_extent(renderer=fig.canvas.get_renderer())
    cw = bb.width / len(code[2]) / ax.get_window_extent().width  # one monospace character, in axes units
    if c.k >= 2:
        q = c.prog(2, 1.0)
        # highlight repeated names
        for (row, col0, n, color) in [(0, 0, 5, C["accent2"]), (2, 4, 5, C["accent2"]), (2, 12, 5, C["accent2"]), (3, 7, 5, C["accent2"]),
                                      (1, 4, 5, C["accent"]), (2, 20, 5, C["accent"])]:
            ax.add_patch(plt.Rectangle((0.06 + col0 * cw - 0.003, 0.80 - row * 0.11), n * cw + 0.006, 0.07,
                                       color=color, alpha=0.18 * q, transform=ax.transAxes))
        ax.text(0.62, 0.70, "“total” appears 4 times\n“price” appears 2 times", fontsize=17, alpha=q, va="top")
    if c.k >= 3:
        ax.text(0.62, 0.42, "To predict code well,\nit helps to copy names\nexactly from earlier.", fontsize=17,
                color=C["accent"], alpha=c.prog(3, 1.0), va="top")


def s_design(fig, c):
    ax = blank_ax(fig)
    p1, p2, p3 = c.prog(1, 1.2), c.prog(2, 1.2), c.prog(4, 1.2)
    def group(x, title, py, col, a):
        ax.text(x + 0.19, 0.93, title, ha="center", fontsize=19, weight="bold", color=col, alpha=a)
        ax.add_patch(plt.Rectangle((x, 0.62), 0.38, 0.18, facecolor=C["line"], alpha=a, transform=ax.transAxes))
        ax.add_patch(plt.Rectangle((x, 0.62), 0.38 * (1 - py), 0.18, facecolor="#b9c4cf", alpha=a, transform=ax.transAxes))
        if py:
            ax.add_patch(plt.Rectangle((x + 0.38 * (1 - py), 0.62), 0.38 * py, 0.18, facecolor=C["accent"], alpha=a, transform=ax.transAxes))
        ax.text(x + 0.19 * (1 - py), 0.71, f"prose {100 - int(py * 100)}%", ha="center", va="center", fontsize=14, alpha=a)
        if py:
            ax.text(x + 0.38 * (1 - py / 2), 0.71, "Python\n20%", ha="center", va="center", fontsize=12, color="white", alpha=a)
    group(0.06, "Group A", 0.2, C["accent"], p1)
    group(0.56, "Group B", 0.0, C["accent2"], p2)
    if c.k >= 3:
        q = c.prog(3, 1.2)
        ax.text(0.5, 0.48, "Same model size  ·  same training method  ·  same amount of text (360 million tokens)",
                ha="center", fontsize=15, alpha=q)
    if c.k >= 4:
        for i, x in enumerate([0.06, 0.56]):
            for j in range(2):
                ax.text(x + 0.09 + j * 0.2, 0.30, f"run {j + 1}", ha="center", fontsize=15, alpha=p3,
                        bbox=dict(boxstyle="round,pad=0.5", fc=C["panel"], ec=[C["accent"], C["accent2"]][i], alpha=p3))
        ax.text(0.5, 0.16, "4 runs in total. Each run starts from different random weights.", ha="center", fontsize=14,
                color=C["muted"], alpha=p3)


def s_rules(fig, c):
    ax = blank_ax(fig)
    items = [
        (1, "Rule 1 · Faster", "The Python group must reach the copying threshold\nat least 30 million tokens sooner, in both runs."),
        (2, "Rule 2 · Stronger", "The gap between the groups must be bigger than\nthe gap between two runs of the same group."),
    ]
    for j, (k, head, body) in enumerate(items):
        if c.k >= k:
            p = c.prog(k, 1.0)
            y = 0.82 - j * 0.33
            ax.text(0.06, y, head, fontsize=21, weight="bold", color=C["accent"], alpha=p)
            ax.text(0.06, y - 0.06, body, fontsize=17, va="top", alpha=p)
    if c.k >= 3:
        ax.text(0.06, 0.12, "Written down before any run finished.", fontsize=16, color=C["accent2"], style="italic", alpha=c.prog(3, 1.0))


def s_measure(fig, c):
    ax = blank_ax(fig)
    tag(ax, "illustration")
    words = ["the", "river", "flows", "into", "the", "sea"]
    shuf = ["sea", "the", "into", "river", "the", "flows"]
    p0 = c.prog(1, 1.0)
    token_row(ax, words, 0.06, 0.82, 0.8, alpha=max(p0, 0.001), fontsize=15)
    token_row(ax, words, 0.50, 0.82, 0.8, alpha=max(p0, 0.001), fontsize=15, colors=["#d8ecf2"] * 6)
    ax.text(0.06, 0.92, "A: first half in the right order", fontsize=14, color=C["muted"], alpha=p0)
    ax.text(0.50, 0.92, "second half: predict this", fontsize=14, color=C["accent"], alpha=p0)
    if c.k >= 2:
        p = c.prog(2, 1.0)
        token_row(ax, shuf, 0.06, 0.58, 0.8, alpha=max(p, 0.001), fontsize=15)
        token_row(ax, words, 0.50, 0.58, 0.8, alpha=max(p, 0.001), fontsize=15, colors=["#d8ecf2"] * 6)
        ax.text(0.06, 0.68, "B: same words, shuffled", fontsize=14, color=C["muted"], alpha=p)
    if c.k >= 3:
        ax.text(0.06, 0.38, "copying score  =  how much easier the second half is after A than after B", fontsize=17,
                alpha=c.prog(3, 1.0))
    if c.k >= 4:
        ax.text(0.06, 0.24, "Same words either way, so the difference comes only from copying in order.", fontsize=15,
                color=C["muted"], alpha=c.prog(4, 1.0))
    if c.k >= 5:
        ax.text(0.06, 0.10, "Threshold for “has started copying”: 0.3 nats", fontsize=16, color=C["accent2"], alpha=c.prog(5, 1.0))


def race_axes(fig, upto: float, show_cross=0.0, track2=0.0, rect=(0.08, 0.24, 0.62, 0.56)):
    bx = fig.add_axes(rect)
    for r in ORDER:
        cv = R[r]["curves"]
        x = np.array(cv["tokens"]) / 1e6
        y = np.array(cv["order_gain"]["prose"])
        m = x <= upto + 1e-9
        if m.sum() < len(x) and upto > 0:
            i = m.sum()
            if i < len(x):  # interpolate the moving tip
                f = (upto - x[i - 1]) / (x[i] - x[i - 1])
                x = np.append(x[:i], upto); y = np.append(y[:i], lerp(y[i - 1], y[i], f))
        else:
            x, y = x[m], y[m]
        bx.plot(x, y, color=COL(r), ls=LS(r), lw=2.6, label=LBL[r])
        if show_cross:
            t = R[r]["tokens_to_0.3"] / 1e6
            bx.plot([t], [0.3], "o", color=COL(r), ms=8, alpha=show_cross)
    if track2:
        cv = D["track2"]["curves"]
        x = np.array(cv["tokens"]) / 1e6
        y = np.array(cv["order_gain"]["prose"])
        n = max(2, int(round(track2 * len(x))))
        bx.plot(x[:n], y[:n], color=C["muted"], lw=3, label="earlier cloud run (DiLoCo)")
    bx.axhline(0.3, color=C["muted"], ls=":", lw=1.2)
    bx.text(362, 0.32, "0.3", fontsize=11, color=C["muted"])
    bx.set_xlim(0, 375); bx.set_ylim(-0.05, 1.6)
    bx.set_xlabel("training tokens (millions)"); bx.set_ylabel("copying score on prose (nats)")
    bx.spines[["top", "right"]].set_visible(False)
    bx.legend(frameon=False, fontsize=12, loc="upper left")
    return bx


def s_race(fig, c):
    upto = lerp(0, 360, c.span(1, 2))
    race_axes(fig, upto, show_cross=c.prog(3, 1.0))
    tx = fig.add_axes([0.73, 0.24, 0.25, 0.56]); tx.axis("off")
    if c.k >= 3:
        p = c.prog(3, 1.0)
        tx.text(0, 0.95, "Crossed 0.3 at:", fontsize=15, weight="bold", alpha=p, va="top")
        for i, r in enumerate(ORDER):
            tx.text(0, 0.82 - i * 0.1, f"{LBL[r]}:  {M(R[r]['tokens_to_0.3'])}", fontsize=13, color=COL(r), alpha=p, va="top")


def s_verdict(fig, c):
    v = D["verdict"]
    tx = fig.add_axes([0.04, 0.17, 0.92, 0.68]); tx.axis("off")
    d1, d2 = v["py0_minus_py20_tokens_to_prose_order_gain_0.3"]
    if c.k >= 1:
        p = c.prog(1, 1.0)
        tx.text(0.02, 0.92, "Rule 1 · Faster?", fontsize=20, weight="bold", color=C["accent"], alpha=p)
        tx.text(0.02, 0.80, f"Run 1: Python group {abs(d1) / 1e6:.1f}M tokens later.   Run 2: {d2 / 1e6:.1f}M tokens sooner.\nNeeded: 30M sooner in both.",
                fontsize=16, va="top", alpha=p)
        if c.k >= 2:
            tx.text(0.80, 0.86, "✗  no", fontsize=26, color=C["bad"], weight="bold", alpha=c.prog(2, 0.8))
    if c.k >= 3:
        p = c.prog(3, 1.0)
        tx.text(0.02, 0.50, "Rule 2 · Stronger?", fontsize=20, weight="bold", color=C["accent"], alpha=p)
        fa, fb = v["final_prose_order_gain"]["py20"], v["final_prose_order_gain"]["py0"]
        tx.text(0.02, 0.38, f"Final copying score:  with Python {fa[0]:.2f} and {fa[1]:.2f}  ·  without {fb[0]:.2f} and {fb[1]:.2f}\n"
                f"Gap between groups: {abs(v['gap_py20_minus_py0']):.2f}    Gap between runs of one group: up to {v['max_within_arm_spread']:.2f}",
                fontsize=16, va="top", alpha=p)
        if c.k >= 4:
            tx.text(0.80, 0.44, "✗  no", fontsize=26, color=C["bad"], weight="bold", alpha=c.prog(4, 0.8))


def s_circuit(fig, c):
    tx = fig.add_axes([0.04, 0.17, 0.92, 0.68]); tx.axis("off")
    p = c.prog(1, 1.0)
    hdr = ["run", "top 3 copying heads", "copying lost with them off", "with 3 random heads off"]
    xs = [0.02, 0.27, 0.52, 0.78]
    for x, h in zip(xs, hdr):
        tx.text(x, 0.90, h, fontsize=14, weight="bold", color=C["muted"], alpha=p)
    for i, r in enumerate(ORDER):
        rr = R[r]
        y = 0.76 - i * 0.13
        rem = [rr["removed"][d] for d in ("cosmopedia", "fineweb", "python")]
        r3 = [rr["random3_removed"][d] for d in ("cosmopedia", "fineweb", "python")]
        tx.text(xs[0], y, LBL[r], fontsize=15, color=COL(r), alpha=p)
        tx.text(xs[1], y, ", ".join(rr["top_heads"]), fontsize=15, family="DejaVu Sans Mono", alpha=p,
                color=C["accent2"] if c.k >= 3 else C["ink"])
        tx.text(xs[2], y, f"{100 * min(rem):.0f}–{100 * max(rem):.0f}%", fontsize=15, alpha=c.prog(2, 1.0))
        tx.text(xs[3], y, f"{round(100 * min(r3)) + 0:+d} to {round(100 * max(r3)) + 0:+d}%", fontsize=15, alpha=c.prog(2, 1.0), color=C["muted"])
    if c.k >= 3:
        tx.text(0.02, 0.12, "Head names: L4H2 = layer 4, head 2. Run 1 of each group uses layer 4; run 2 uses layers 6–7.",
                fontsize=14, color=C["accent2"], alpha=c.prog(3, 1.0))


def s_python_does(fig, c):
    ax = blank_ax(fig)
    e = D["examples"]
    p = c.prog(1, 1.0)
    code_box(ax, e["py0"]["prompt"] + e["py0"]["body"], 0.02, 0.92, 0.45, 0.62, title="no Python in training", color=C["accent2"], alpha=max(p, .001), fontsize=12)
    if c.k >= 2:
        q = c.prog(2, 1.0)
        code_box(ax, e["py20"]["prompt"] + e["py20"]["body"], 0.52, 0.92, 0.46, 0.62, title="20% Python in training", color=C["accent"], alpha=max(q, .001), fontsize=12)
    pr = D["parse_rate"]
    if c.k >= 3:
        ax.text(0.02, 0.18, f"Code that is valid Python:  no Python {pct(pr['local-24m-py0-s42'])}, {pct(pr['local-24m-py0-s43'])}"
                f"   ·   with Python {pct(pr['local-24m-py20-s42'])}, {pct(pr['local-24m-py20-s43'])}", fontsize=15, alpha=c.prog(3, 1.0))
    if c.k >= 4:
        ax.text(0.02, 0.08, "Valid is not the same as correct: this function doesn't reverse anything.", fontsize=14,
                color=C["muted"], alpha=c.prog(4, 1.0))


def s_edge(fig, c):
    bx = fig.add_axes([0.10, 0.24, 0.45, 0.56])
    vals = [R[r]["copy_top1_S32"] for r in ORDER]
    p = c.prog(1, 1.5)
    bx.bar(range(4), [v * p for v in vals], color=[COL(r) for r in ORDER])
    for i, v in enumerate(vals):
        if p > 0.9:
            bx.text(i, v + 0.004, pct(v), ha="center", fontsize=13)
    bx.set_xticks(range(4), [LBL[r].replace(", ", "\n") for r in ORDER], fontsize=11)
    bx.set_ylim(0, 0.22); bx.set_title("random tokens repeated: top guess correct", fontsize=13)
    bx.spines[["top", "right"]].set_visible(False)
    tx = fig.add_axes([0.60, 0.24, 0.36, 0.56]); tx.axis("off")
    if c.k >= 2:
        tx.text(0, 0.8, "A small edge for the\nPython group, in both runs.", fontsize=17, va="top", alpha=c.prog(2, 1.0))
    if c.k >= 3:
        tx.text(0, 0.45, "With only two runs per group,\nthis is a hint, not a result.", fontsize=16, va="top", color=C["muted"], alpha=c.prog(3, 1.0))


def s_surprise(fig, c):
    race_axes(fig, 360, show_cross=1.0, track2=c.span(1, 2), rect=(0.08, 0.24, 0.62, 0.56))
    tx = fig.add_axes([0.73, 0.24, 0.25, 0.56]); tx.axis("off")
    if c.k >= 2:
        tx.text(0, 0.9, "Earlier cloud run:\ncrossed 0.3 at ≈229M tokens", fontsize=15, color=C["muted"], va="top", alpha=c.prog(2, 1.0))
    if c.k >= 3:
        tx.text(0, 0.55, "These runs:\n≈35–39M tokens\n\nabout 6× sooner", fontsize=15, color=C["accent"], va="top", alpha=c.prog(3, 1.0))


def s_summary(fig, c):
    ax = blank_ax(fig)
    pts = ["Guess: code, with its repeated names, teaches a model to copy.",
           "Test: train with 20% Python and with none, two runs each, rules written first.",
           "Result: both groups start copying at the same time, equally strongly,\nusing the same kind of 3-head circuit.",
           "Python does teach Python: only that group writes code that parses.",
           "The bigger difference came from how the model was trained."]
    for i, s in enumerate(pts):
        if c.k >= i:
            ax.text(0.04, 0.88 - i * 0.17, "•  " + s, fontsize=18, va="top", alpha=c.prog(i, 1.0))


SCENES = [
    Scene("Introduction", [
        "In the previous video, we saw how a language model learns to copy from earlier in the text, using parts called induction heads.",
        "Our larger model, with twenty four million parameters, copies far better than the small models we trained on children's stories.",
        "That larger model was trained on three kinds of text: textbook-style writing, web pages, and computer code written in a language called Python. So a natural question is: was it the code that taught it to copy?",
    ], s_intro),
    Scene("Why code was a reasonable guess", [
        "Here is why that seemed likely.",
        "Here is a tiny piece of Python, written for this video. It adds up a list of prices.",
        "Notice how the same names come back again and again. The word total appears four times, and the word price appears twice.",
        "To predict code well, a model has to copy names exactly from earlier in the text. So code should give a model lots of practice at copying.",
    ], s_guess),
    Scene("Designing a fair test", [
        "The way to test this is to train two groups of models, and change only one thing between them.",
        "Group A is trained on the same mix as before: eighty percent ordinary prose, and twenty percent Python code.",
        "Group B is trained on prose only, with no Python at all.",
        "Everything else is kept the same: the same model size, the same training method, and the same amount of text, three hundred and sixty million tokens.",
        "We trained each group twice, starting from different random weights each time. That makes four runs in total, and it shows us how much results vary just by chance.",
    ], s_design),
    Scene("Writing the rules first", [
        "Before any run finished, we wrote down exactly what would count as a yes. This stops us from moving the goalposts after we see the results.",
        "Rule one: Python makes copying start faster, if the Python group reaches a copying threshold at least thirty million tokens sooner, in both of its runs.",
        "Rule two: Python makes copying stronger, if the final gap between the two groups is bigger than the gap between two runs of the same group.",
        "If neither rule is met, the answer is no.",
    ], s_rules),
    Scene("How we measure copying", [
        "To measure copying on ordinary prose, we use a simple trick.",
        "We take a passage of real text, and show it to the model twice. We then measure how well the model predicts the second copy.",
        "As a comparison, we also show the model the same words in a shuffled order first, and again measure the second half.",
        "Our copying score is how much easier the second half is after the real passage than after the shuffled one.",
        "The words are the same either way, so any difference can only come from copying in the right order. The score is measured in a unit called nats, which tracks how much less surprised the model is.",
        "We count a model as having started to copy once its score passes zero point three.",
    ], s_measure),
    Scene("The race", [
        "Here are the four runs, side by side. Blue lines are the Python group, and orange lines are the group with no Python.",
        "At first, none of them copy at all.",
        "Then, at almost exactly the same moment, all four start to copy, and they keep improving together for the rest of training.",
        "The dots show where each run crossed the threshold: between about thirty five and thirty nine million tokens, for both groups.",
    ], s_race),
    Scene("The verdict", [
        "So, what do the rules say?",
        "For rule one, the Python group was one point three million tokens slower in the first pair of runs, and three point seven million tokens faster in the second. We needed thirty million tokens faster, in both. So rule one fails.",
        "For rule two, we compare the final copying scores. They are nearly identical.",
        "The gap between the two groups is just zero point zero two, which is smaller than the gap between two runs of the same group. So rule two fails too.",
        "The answer is no. Python code neither speeds up nor strengthens copying in prose.",
    ], s_verdict),
    Scene("The same machinery inside", [
        "We can also look inside each model, using the test from the previous video: switch off the strongest copying heads, and see what breaks.",
        "In every one of the four runs, switching off just three heads removes most of the copying, between fifty seven and ninety one percent depending on the run and the kind of text. Switching off three random heads changes almost nothing.",
        "So a model that has never seen any code builds the same kind of copying circuit. Interestingly, where the circuit ends up, in layer four or in layers six and seven, depends on the random starting weights, not on whether Python was in the training text.",
    ], s_circuit),
    Scene("What Python does change", [
        "So does Python make any difference at all? Yes, for code itself.",
        "We asked each model to finish a short Python function. The model trained without Python simply writes three backticks, the symbol that ends a block of code in a web page, and stops.",
        "The model trained with Python writes something that looks like code.",
        "About a quarter of the Python group's answers are valid Python that a computer can read. For the group without Python, it is zero.",
        "But valid is not the same as correct. This function, for example, does not actually reverse anything. These are small models, and their code is mostly nonsense in the right shape.",
    ], s_python_does),
    Scene("A small hint", [
        "There is one more small difference.",
        "On the test with repeated random tokens, the Python group copies slightly better in both of its runs.",
        "But with only two runs per group, this is a hint worth testing further, not a result we can rely on.",
    ], s_edge),
    Scene("The real surprise", [
        "The biggest surprise came from comparing these runs with our earlier cloud run.",
        "That run used exactly the same model, and exactly the same mix of text with twenty percent Python. Here it is in grey. It did not pass the copying threshold until about two hundred and twenty nine million tokens.",
        "The new runs passed it after about thirty six million tokens, roughly six times sooner. What changed was how the model was trained, along with the order in which it saw the text. How it was trained is the subject of the next video.",
    ], s_surprise),
    Scene("Summary", [
        "To sum up.",
        "We guessed that code, with all its repeated names, teaches a model to copy. We tested it fairly, with and without Python, two runs each, and wrote the rules down first.",
        "Both groups started copying at the same time, just as strongly, using the same kind of three-head circuit.",
        "Python does teach a model to write Python, at least a little.",
        "But the much bigger difference came from how the model was trained, not from what it read.",
    ], s_summary),
]

if __name__ == "__main__":
    build("python_copying", SERIES, SCENES, poster_at=8.0)
