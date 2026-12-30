"""Explainer video 1: "What is an induction head?" (site §6).

    PYTHONPATH=. .venv-gpu/bin/python scripts/videos/induction_head.py

Numbers come from scripts/videos/data/induction.json, made by
scripts/videos/induction_data.py from runs/local-24m-py20-s42.
Pictures marked "illustration" are schematic, not model data.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import C, Scene, blank_ax, build, lerp, token_row  # noqa: E402

D = json.load(open(Path(__file__).resolve().parent / "data/induction.json"))
SERIES = "Explainer · What is an induction head?"
DOG = D["sentences"][2]
TOK = DOG["tokens"]                      # 24 tokens, name = 8..12 and 19..23
PRED = DOG["predictions"]                # PRED[i] = guess at position i for token i+1
ATT = np.array(DOG["attn_head"])
NAME1, NAME2 = list(range(8, 13)), list(range(19, 24))
TL = D["timeline"]
AB = D["ablation"]
HEAD = D["head"]                          # "L4H2"
pct = lambda x: f"{100 * x:.0f}%" if x >= 0.01 else f"{100 * x:.2f}%"


def tag(ax, text="illustration", x=0.99, y=0.99):
    ax.text(x, y, text, ha="right", va="top", fontsize=11, color=C["muted"], style="italic", transform=ax.transAxes)


def arc(ax, x0, x1, y, rad=-0.45, color=None, lw=2.5, alpha=1.0, ls="-", y1=None):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y if y1 is None else y1), connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>",
                                 mutation_scale=16, lw=lw, color=color or C["accent"], alpha=alpha, ls=ls,
                                 transform=ax.transAxes))


def two_rows(ax, alpha_name=0.0, y1=0.75, y2=0.45, show=24, colors=None):
    cols = colors or [C["code"]] * 24
    if alpha_name:
        cols = [(lerp_color(C["code"], "#f6d5bf", alpha_name) if i in NAME1 + NAME2 else c) for i, c in enumerate(cols)]
    r1 = token_row(ax, TOK[:14][:show], 0.02, y1, 1.0, colors=cols[:14])
    r2 = token_row(ax, TOK[14:][:max(0, show - 14)], 0.02, y2, 1.0, colors=cols[14:]) if show > 14 else []
    return r1 + r2


def lerp_color(a, b, x):
    a = np.array(plt.matplotlib.colors.to_rgb(a)); b = np.array(plt.matplotlib.colors.to_rgb(b))
    return tuple(a + (b - a) * x)


# ------------------------------------------------------------------ scenes
def s_title(fig, c):
    ax = blank_ax(fig)
    ax.text(0.5, 0.66, "What is an induction head?", ha="center", fontsize=40, weight="bold")
    ax.text(0.5, 0.52, "How a small language model learns to copy from earlier in the text", ha="center",
            fontsize=19, color=C["muted"])
    p = c.prog(1, 2.0)
    if p > 0:
        r = token_row(ax, ["A", "B", "…", "A", "?"], 0.33, 0.26, 1.0, fontsize=22, h=0.13, alpha=p)
        arc(ax, r[3][0], r[1][0], 0.33, rad=0.5, alpha=p)
        ax.text(r[4][0], 0.12, "B", ha="center", fontsize=22, color=C["accent2"], weight="bold", alpha=c.prog(2, 1.5))


def s_next_word(fig, c):
    ax = blank_ax(fig)
    nw = D["next_word"]
    ax.text(0.02, 0.88, nw["text"] + " ___", fontsize=24, family="DejaVu Sans Mono")
    p = c.prog(2, 3.0)
    top = nw["top"]
    for i, (w, v) in enumerate(top):
        y = 0.70 - i * 0.082
        ax.text(0.16, y, repr(w.strip()), ha="right", va="center", fontsize=15, family="DejaVu Sans Mono", alpha=min(1, p * 3))
        ax.add_patch(plt.Rectangle((0.18, y - 0.028), 0.62 * (v / top[0][1]) * p, 0.056, color=C["accent"], transform=ax.transAxes))
        if p > 0.9:
            ax.text(0.19 + 0.62 * v / top[0][1], y, pct(v), va="center", fontsize=13, color=C["muted"])
    if p > 0:
        ax.text(0.98, 0.04, "real guesses from our 24-million-parameter model", ha="right", fontsize=11,
                color=C["muted"], style="italic")


def s_tokens(fig, c):
    ax = blank_ax(fig)
    show = int(lerp(0, 24, c.prog(1, 6.0)))
    two_rows(ax, alpha_name=c.prog(3, 1.0), show=max(show, 0))
    if c.k >= 3:
        ax.text(0.02, 0.22, "the made-up name “Fizzlewick” becomes 5 tokens:  F | izz | le | w | ick", fontsize=17,
                color=C["accent2"], alpha=c.prog(3, 1.0))


def s_puzzle(fig, c):
    ax = blank_ax(fig)
    r = two_rows(ax, alpha_name=1.0, y1=0.93, y2=0.47)
    def bars(idx, base, k, label):
        p = c.prog(k, 1.6)
        for j, pos in enumerate(idx[1:]):
            x, w = r[pos]
            v = PRED[pos - 1]["p_true"]
            ax.add_patch(plt.Rectangle((x - w / 2.6, base), w / 1.3, 0.2 * v * p, color=C["accent2"] if k > 1 else C["muted"], transform=ax.transAxes))
            if p > 0.95:
                ax.text(x, base + 0.2 * v + 0.015, pct(v), ha="center", fontsize=12)
        if p > 0:
            ax.plot([r[idx[0]][0] - 0.03, r[idx[-1]][0] + 0.03], [base, base], color=C["line"], lw=1, transform=ax.transAxes)
            ax.text(0.02, base + 0.08, label, fontsize=13, color=C["muted"], alpha=p, va="center")
    bars(NAME1, 0.62, 1, "first time: chance the model\ngives the right next piece")
    bars(NAME2, 0.16, 2, "second time")


def s_attention(fig, c):
    ax = blank_ax(fig)
    tag(ax)
    toks = TOK[14:20]
    r = token_row(ax, toks, 0.18, 0.62, 1.3, fontsize=18, h=0.12)
    cur = r[-1]
    ax.text(cur[0], 0.48, "current\ntoken", ha="center", va="top", fontsize=12, color=C["accent2"])
    ws = [0.3, 0.1, 0.15, 0.25, 0.6]
    p = c.prog(1, 2.0)
    for (x, _), wgt in zip(r[:-1], ws):
        arc(ax, cur[0], x, 0.69, rad=0.35, lw=1 + 7 * wgt, alpha=p * (0.35 + 0.65 * wgt))
    if c.k >= 3:
        q = c.prog(3, 2.0)
        for L in range(10):
            for h in range(8):
                ax.add_patch(plt.Rectangle((0.66 + h * 0.03, 0.30 - L * 0.028), 0.024, 0.022, color=C["accent"],
                                           alpha=q * (0.25 + 0.75 * ((L * 8 + h) % 5 == 0)), transform=ax.transAxes))
        ax.text(0.78, 0.335, "10 layers × 8 heads = 80 heads", ha="center", fontsize=14, alpha=q)


def s_rule(fig, c):
    ax = blank_ax(fig)
    if c.k < 4:
        tag(ax)
        r = token_row(ax, ["A", "B", "…", "…", "A", "?"], 0.22, 0.6, 1.0, fontsize=24, h=0.14)
        if c.k >= 1:
            arc(ax, r[4][0], r[0][0], 0.68, rad=0.4, ls="--", color=C["muted"], alpha=c.prog(1, 1.0))
            ax.text(lerp(r[0][0], r[4][0], .5), 0.93, "1. find where the current token appeared before", ha="center", fontsize=14, color=C["muted"], alpha=c.prog(1, 1.0))
        if c.k >= 2:
            arc(ax, r[0][0], r[1][0], 0.52, rad=0.6, color=C["accent"], alpha=c.prog(2, 1.0))
            ax.text(r[1][0], 0.36, "2. look at the token that came next", ha="center", fontsize=14, color=C["accent"], alpha=c.prog(2, 1.0))
        if c.k >= 3:
            ax.text(r[5][0], 0.42, "B", ha="center", fontsize=26, weight="bold", color=C["accent2"], alpha=c.prog(3, 1.0))
            ax.text(r[5][0], 0.30, "3. guess it", ha="center", fontsize=14, color=C["accent2"], alpha=c.prog(3, 1.0))
    else:
        r = two_rows(ax, alpha_name=1.0, y1=0.80, y2=0.42)
        q = c.prog(4, 1.5)
        row = ATT[19]
        for j in np.argsort(-row)[:3]:
            j = int(j)
            yj = 0.80 - 0.06 if j < 14 else 0.47
            arc(ax, r[19][0], r[j][0], 0.47, y1=yj, rad=-0.2, lw=1 + 8 * row[j], alpha=q * max(0.25, row[j]),
                color=C["accent"])
        if q > 0.6:
            ax.text(r[9][0], 0.9, f"{pct(row[9])} of attention", ha="center", fontsize=14, color=C["accent"], weight="bold")
            ax.text(r[19][0], 0.31, "current token", ha="center", fontsize=12, color=C["accent2"])
            ax.text(0.02, 0.15, f"Real attention of head {HEAD} in our model, at the second “F”.", fontsize=14, color=C["muted"])


def s_gibberish(fig, c):
    ax = blank_ax(fig)
    tokens = D["random_example"]["tokens"]
    n = D["random_example"]["seg_len"]
    p = c.prog(2, 2.0)
    r1 = token_row(ax, tokens[:n], 0.02, 0.72, 0.95, fontsize=15, alpha=max(p, 0.001))
    if c.k >= 3:
        q = c.prog(3, 2.0)
        token_row(ax, tokens[n:], 0.02, 0.42, 0.95, fontsize=15, alpha=max(q, 0.001), colors=["#d8ecf2"] * n)
        ax.text(0.02, 0.58, "first time: random, nothing to predict", fontsize=15, color=C["muted"], alpha=q)
        ax.text(0.02, 0.28, "second time: every token can be predicted by copying", fontsize=15, color=C["accent"], alpha=c.prog(4, 1.0))


def heat(ax, a, tokens, n, stripe_alpha=0.0):
    m = np.ma.masked_where(np.triu(np.ones_like(a), 1) > 0, a)
    ax.imshow(m, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(tokens)), [t.strip()[:9] for t in tokens], rotation=70, fontsize=9, family="DejaVu Sans Mono")
    ax.set_yticks(range(len(tokens)), [t.strip()[:9] for t in tokens], fontsize=9, family="DejaVu Sans Mono")
    ax.axhline(n - 0.5, color=C["accent2"], lw=1, ls=":")
    if stripe_alpha:
        for i in range(n, 2 * n):
            ax.add_patch(plt.Rectangle((i - n + 1 - 0.5, i - 0.5), 1, 1, fill=False, ec=C["accent2"], lw=2.2, alpha=stripe_alpha))


def s_heatmap(fig, c):
    tokens = D["random_example"]["tokens"]
    n = D["random_example"]["seg_len"]
    ax = fig.add_axes([0.08, 0.27, 0.40, 0.57])
    heat(ax, np.array(TL[-1]["attn_example"]), tokens, n, stripe_alpha=c.prog(3, 1.0))
    ax.set_ylabel("position doing the looking", fontsize=12)
    tx = fig.add_axes([0.54, 0.19, 0.42, 0.64]); tx.axis("off")
    lines = [
        (1, f"Head {HEAD}, after 360 million tokens of training"),
        (2, "Each row: a position doing the looking.\nEach column: an earlier position.\nDarker = more attention."),
        (3, "Second half: a diagonal stripe, one step\nright of where the same token appeared before."),
        (4, "Leftover attention often rests on the\nvery first token."),
    ]
    y = 0.92
    for k, s in lines:
        if c.k >= k:
            tx.text(0, y, s, fontsize=15, va="top", alpha=c.prog(k, 1.0), color=C["accent2"] if k == 3 else C["ink"])
        y -= 0.06 + 0.075 * s.count("\n") + 0.08


def s_training(fig, c):
    tokens = D["random_example"]["tokens"]
    n = D["random_example"]["seg_len"]
    # follow the narration: start (0M), then 30M, then 30M→90M, then 90M→360M, then hold
    if c.k <= 1:
        i = 0
    elif c.k == 2:
        i = 1
    elif c.k == 3:
        i = int(round(lerp(1, 3, c.span(3, 3))))
    elif c.k == 4:
        i = int(round(lerp(3, len(TL) - 1, c.span(4, 4))))
    else:
        i = len(TL) - 1
    ax = fig.add_axes([0.08, 0.27, 0.38, 0.52])
    heat(ax, np.array(TL[i]["attn_example"]), tokens, n)
    ax.set_title(f"after {TL[i]['tokens'] / 1e6:.0f} million tokens", fontsize=15, color=C["accent"], weight="bold")
    bx = fig.add_axes([0.56, 0.27, 0.40, 0.48])
    xs = [t["tokens"] / 1e6 for t in TL]
    ys = [t["induction_score"] for t in TL]
    bx.plot(xs, ys, color=C["line"], lw=2)
    bx.plot(xs[: i + 1], ys[: i + 1], color=C["accent"], lw=3, marker="o")
    bx.annotate(f"{100 * ys[i]:.0f}%", (xs[i], ys[i]), xytext=(8, -16), textcoords="offset points", fontsize=14, weight="bold", color=C["accent"])
    bx.set_ylim(0, 1); bx.set_xlim(-10, 370)
    bx.set_xlabel("training tokens (millions)")
    bx.set_title("attention on the right earlier token\n(average over 64 random sequences)", fontsize=13)
    bx.spines[["top", "right"]].set_visible(False)


def s_caveat(fig, c):
    bx = fig.add_axes([0.08, 0.24, 0.55, 0.55])
    xs = [t["tokens"] / 1e6 for t in TL]
    bx.plot(xs, [t["induction_score"] for t in TL], color=C["accent"], lw=3, label="head looks at the right token")
    p = c.prog(1, 1.5)
    bx.plot(xs, [t["top1_second_copy"] for t in TL], color=C["accent2"], lw=3, alpha=p, label="model's top guess is correct")
    bx.set_ylim(0, 1); bx.set_xlabel("training tokens (millions)")
    bx.legend(frameon=False, fontsize=13, loc="upper left")
    bx.spines[["top", "right"]].set_visible(False)
    tx = fig.add_axes([0.66, 0.2, 0.32, 0.6]); tx.axis("off")
    fin = TL[-1]
    if c.k >= 1:
        tx.text(0, 0.85, f"At 360M tokens:\nlooks right {pct(fin['induction_score'])}\nguesses right {pct(fin['top1_second_copy'])}", fontsize=16, va="top", alpha=p)
    if c.k >= 3:
        tx.text(0, 0.35, "Pure chance:\n1 in 16,384", fontsize=16, va="top", color=C["muted"], alpha=c.prog(3, 1.0))


def s_ablation(fig, c):
    tx = fig.add_axes([0.04, 0.17, 0.92, 0.68]); tx.axis("off")
    if c.k <= 3:
        tag(tx, "how the test works")
        for j, (lbl, col) in enumerate([("all heads working", C["accent"]), (f"3 induction heads off\n({', '.join(AB['top3']['heads'])})", C["bad"]),
                                        (f"3 random heads off\n({', '.join(AB['random3']['heads'])})", C["muted"])]):
            if c.k >= min(j + 1, 3):
                tx.text(0.08 + j * 0.31, 0.55, lbl, fontsize=17, ha="left", va="center", color=col, alpha=c.prog(min(j + 1, 3), 1.0))
        return
    p = c.prog(4, 2.0)
    bx = fig.add_axes([0.08, 0.24, 0.38, 0.5])
    vals = [AB["none"]["random_copy_top1"], AB["top3"]["random_copy_top1"], AB["random3"]["random_copy_top1"]]
    cols = [C["accent"], C["bad"], C["muted"]]
    bx.bar(range(3), [v * p for v in vals], color=cols)
    for i, v in enumerate(vals):
        if p > 0.9:
            bx.text(i, v + 0.004, pct(v), ha="center", fontsize=14)
    bx.set_xticks(range(3), ["all on", "induction\nheads off", "random\nheads off"], fontsize=12)
    bx.set_title("random tokens, second copy:\ntop guess correct", fontsize=13)
    bx.set_ylim(0, 0.18); bx.spines[["top", "right"]].set_visible(False)
    if c.k >= 6:
        q = c.prog(6, 2.0)
        cx = fig.add_axes([0.56, 0.24, 0.38, 0.5])
        doms = ["cosmopedia", "fineweb", "python"]
        names = ["textbook-style", "web text", "Python code"]
        removed = [1 - AB["top3"]["order_gain"][d] / AB["none"]["order_gain"][d] for d in doms]
        cx.bar(range(3), [r * q for r in removed], color=C["bad"])
        for i, v in enumerate(removed):
            if q > 0.9:
                cx.text(i, v + 0.02, pct(v), ha="center", fontsize=14)
        cx.set_xticks(range(3), names, fontsize=12)
        cx.set_ylim(0, 1); cx.set_title("ordinary text: share of copying benefit\nlost with the 3 induction heads off", fontsize=13)
        cx.spines[["top", "right"]].set_visible(False)


def s_recap(fig, c):
    ax = blank_ax(fig)
    pts = ["A language model guesses the next token.",
           "Attention lets it look back at earlier tokens; each head has its own habit.",
           "An induction head: find where the current token appeared before,\nthen look at what came next.",
           "In our model it forms quickly, between about 30 and 90 million tokens.",
           "Switch off three such heads and the model largely stops copying."]
    for i, s in enumerate(pts):
        if c.k >= i:
            ax.text(0.04, 0.88 - i * 0.17, "•  " + s, fontsize=19, va="top", alpha=c.prog(i, 1.0))


SCENES = [
    Scene("Introduction", [
        "This video explains one of the first tricks that a language model learns: copying from earlier in the text.",
        "Researchers call the part of the model that does this an induction head.",
        "We will build up the idea step by step, starting from the very basics, and then look inside a real model that we trained, to watch this part appear.",
    ], s_title),
    Scene("A language model guesses the next token", [
        "First, what does a language model actually do?",
        "It reads some text, and guesses what comes next. That is the only thing it is trained to do.",
        "Here is a real example from our small model. Given the words, yesterday I walked my dog to the, it gives every possible next word a probability.",
        "Park gets the highest probability, followed by beach, forest, and house. Unlikely words get almost nothing.",
        "During training, the model sees hundreds of millions of examples like this, and after each one it is nudged, very slightly, towards better guesses.",
    ], s_next_word),
    Scene("Text is read as tokens", [
        "Next, the model does not read whole words.",
        "It reads small pieces of text called tokens. Common words are usually a single token, while rare words are split into several pieces.",
        "Here is a test sentence, split exactly the way our model sees it.",
        "Notice the dog's name, Fizzlewick. We made this name up, so the model is very unlikely to have seen it during training. It is split into five pieces: F, izz, le, w, and ick.",
        "The model has to predict these pieces one at a time, from left to right.",
    ], s_tokens),
    Scene("A puzzle", [
        "Now here is the puzzle.",
        "The first time the name appears, the model cannot know how it continues. After the letter F, it gives the correct next piece, izz, a chance of less than one in a thousand.",
        "But the second time, after the words, I took F, it gives izz a chance of ninety four percent. The other pieces of the name jump too, to between seventy two and ninety nine percent.",
        "So the model has learned something useful: a name that appeared earlier can be copied. The question is, how does it do that?",
    ], s_puzzle),
    Scene("Attention: looking back", [
        "To answer that, we need one more idea, called attention.",
        "When the model works out its guess at one position, it is allowed to look back at all of the earlier tokens, and decide how much each of them matters right now.",
        "You can picture this as arrows pointing back from the current token. A thicker arrow means more attention.",
        "The model has many separate attention units, called heads, working side by side, and each head learns its own habit of where to look. Our model has ten layers with eight heads in each, so eighty heads in total.",
    ], s_attention),
    Scene("The induction rule", [
        "An induction head is a head with one particular habit.",
        "At each position, it looks for an earlier place where the current token appeared before.",
        "Then, instead of looking at that earlier copy itself, it looks at the token that came right after it.",
        "That following token is a very good guess for what comes next now. In short: if A was followed by B before, and A appears again, guess B.",
        "Here is the real attention of one head in our model, called layer four, head two, at the second F in our sentence. Ninety five percent of its attention goes to izz, the token that followed the first F. That is exactly the induction rule.",
    ], s_rule),
    Scene("A cleaner test: repeated gibberish", [
        "But how can we be sure that the model is really copying?",
        "With real words, it might partly be using meaning, or common spelling patterns. So researchers use a cleaner test.",
        "We take eight random tokens, which make no sense together.",
        "Then we repeat them. The first time through, nothing can be predicted, because the tokens are random.",
        "But the second time through, every token can be predicted, by copying from the first time. So any success in the second half can only come from copying.",
    ], s_gibberish),
    Scene("What the head does with gibberish", [
        "Here is what layer four, head two, does with exactly this random sequence.",
        "This grid shows its attention. Each row is a position doing the looking, and each column is an earlier position being looked at. Darker squares mean more attention.",
        "In the second half, there is a clear diagonal stripe, sitting one step to the right of where the same token appeared before. That stripe is the induction rule in action: each token looks at the token that followed its earlier copy.",
        "Where the head has nothing useful to do, much of its attention rests on the very first token. That is a common habit of attention heads, and it is harmless.",
    ], s_heatmap),
    Scene("Watching the head form during training", [
        "Now let's watch this head form during training.",
        "We saved a copy of the model every thirty million tokens of training text. At the very start, the model is random, and this head shows no pattern at all.",
        "After thirty million tokens there is still almost nothing.",
        "Then, between thirty and ninety million tokens, the stripe appears quite quickly.",
        "After that, it keeps sharpening slowly for the rest of training.",
        "On the right, we measure the same thing as a number: the average attention that the head pays to the right earlier token. It rises from about two percent at the start, to forty three percent at sixty million tokens, and to about eighty percent by the end.",
    ], s_training),
    Scene("Looking is not the same as copying", [
        "One honest caveat.",
        "Looking at the right place is not the same as copying it perfectly. On random tokens, the model's top guess is correct only about fifteen percent of the time at the end, even though this head looks at the right token about eighty percent of the time.",
        "Random tokens are much harder to copy than real words, partly because many of them are rare pieces that the model almost never needs to write.",
        "Still, fifteen percent is far above pure chance, which is one in sixteen thousand.",
    ], s_caveat),
    Scene("Proof: switch the heads off", [
        "So far we have seen that the head looks at the right place. But does the model actually depend on it?",
        "To find out, we switch heads off and see what breaks. Switching off means replacing a head's output with its average output, so it can no longer pass along anything about the text in front of it.",
        "We switched off the three strongest induction heads together.",
        "As a fair comparison, we also switched off three heads chosen at random.",
        "With all heads working, the model's top guess for the second copy of random tokens is right about eleven percent of the time in this test. With the three induction heads off, that drops to almost zero. With three random heads off, nothing is lost.",
        "Ordinary text tells the same story.",
        "Real text also gets easier to predict when a passage repeats. With the three induction heads off, most of that benefit disappears too: between sixty eight and seventy seven percent of it, depending on the kind of text.",
    ], s_ablation),
    Scene("Summary", [
        "To sum up. A language model guesses the next token.",
        "Attention lets it look back at earlier tokens, and each head develops its own habit of where to look.",
        "An induction head has learned one specific habit: find where the current token appeared before, and look at what came next.",
        "In our model, this habit forms fairly quickly, between about thirty and ninety million tokens of training.",
        "And if we switch off just three of these heads, the model largely loses its ability to copy. Researchers think heads like these are one of the building blocks behind how larger models make use of long passages of text.",
    ], s_recap),
]

if __name__ == "__main__":
    build("induction_head", SERIES, SCENES, poster_at=8.0)
