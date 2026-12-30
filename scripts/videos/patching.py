"""Explainer video 5: "Activation patching: how we find which part does what" (site §4).

    PYTHONPATH=. .venv-gpu/bin/python scripts/videos/patching.py

Numbers come from scripts/videos/data/patching.json (scripts/videos/patching_data.py):
averages over the diagnostic pairs from results/followups/patching_position_specific.json
(REPORT.md §2.3), and two worked examples run on the 9M baseline. The grid of internal
states is a schematic illustration.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import C, Scene, blank_ax, build, lerp, pct, tag, token_row  # noqa: E402

D = json.load(open(Path(__file__).resolve().parent / "data/patching.json"))
SERIES = "Explainer · Activation patching"
PR = D["pronoun_example"]
EX = D["example"]
NL = D["n_layer"]


def s_intro(fig, c):
    ax = blank_ax(fig)
    ax.text(0.5, 0.66, "Activation patching", ha="center", fontsize=40, weight="bold")
    ax.text(0.5, 0.52, "How we find which part of a model carries which piece of information", ha="center", fontsize=19, color=C["muted"])


def prompt_with_answer(ax, prompt, answer, p, y, col, alpha=1.0, hl=None):
    ax.text(0.03, y, prompt, fontsize=19, family="DejaVu Sans Mono", alpha=alpha, va="center")
    if hl:
        ax.text(0.03, y - 0.075, hl, fontsize=13, color=C["accent2"], alpha=alpha, va="center")
    ax.text(0.97, y, f"→ “{answer.strip()}”  {pct(p)}", ha="right", fontsize=19, color=col, weight="bold", alpha=alpha, va="center")


def s_question(fig, c):
    ax = blank_ax(fig)
    if c.k >= 1:
        prompt_with_answer(ax, PR["clean_prompt"] + " ___", PR["target"], PR["clean"]["p_target"], 0.80, C["accent"], alpha=c.prog(1, 1.0))
    if c.k >= 2:
        ax.text(0.03, 0.62, "Somewhere inside, the model must carry the information “Mia is a girl”\nfrom the word Mia to the blank.", fontsize=17, va="top", alpha=c.prog(2, 1.0))
    if c.k >= 3:
        ax.text(0.03, 0.36, "But which layer carries it? Which part? At which position?", fontsize=18, color=C["accent2"], alpha=c.prog(3, 1.0))
    ax.text(0.97, 0.03, "real answers from our 9M children's-story model", ha="right", fontsize=11, color=C["muted"], style="italic")


def s_two_runs(fig, c):
    ax = blank_ax(fig)
    prompt_with_answer(ax, PR["clean_prompt"] + " ___", PR["target"], PR["clean"]["p_target"], 0.82, C["accent"])
    ax.text(0.03, 0.92, "clean prompt", fontsize=14, color=C["muted"])
    if c.k >= 1:
        q = c.prog(1, 1.0)
        prompt_with_answer(ax, PR["corrupted_prompt"] + " ___", PR["distractor"], PR["corrupted"]["p_distractor"], 0.55, C["accent2"], alpha=q)
        ax.text(0.03, 0.65, "corrupted prompt: one word swapped", fontsize=14, color=C["muted"], alpha=q)
    if c.k >= 3:
        q = c.prog(3, 1.0)
        ax.text(0.03, 0.32, f"Preference for “{PR['target'].strip()}” over “{PR['distractor'].strip()}” (logit difference):", fontsize=16, alpha=q)
        ax.text(0.03, 0.22, f"clean {PR['clean']['logit_diff']:+.1f}     corrupted {PR['corrupted']['logit_diff']:+.1f}", fontsize=20,
                family="DejaVu Sans Mono", alpha=q)


GRID_POS = ["One", " day", ",", " Mia", " was", " very", " happy", ",", " so"]


def grid(ax, alpha=1.0, patch=None, patch_alpha=0.0, label_patch=""):
    """Schematic: rows = layers, columns = positions; each cell = the model's internal state there."""
    n_pos = len(GRID_POS)
    x0, w = 0.10, 0.062
    for j, t in enumerate(GRID_POS):
        ax.text(x0 + j * w + w / 2, 0.05, t.strip(), ha="center", fontsize=13, family="DejaVu Sans Mono", alpha=alpha,
                color=C["accent2"] if j == 3 else C["ink"])
    for l in range(NL + 1):
        ax.text(x0 - 0.01, 0.12 + l * 0.095 + 0.04, "input" if l == 0 else f"after layer {l}", ha="right", va="center", fontsize=11, color=C["muted"], alpha=alpha)
        for j in range(n_pos):
            fc = C["code"]
            if patch and (l, j) == patch:
                fc = plt.matplotlib.colors.to_hex(np.array(plt.matplotlib.colors.to_rgb(C["code"])) * (1 - patch_alpha) + np.array(plt.matplotlib.colors.to_rgb(C["accent"])) * patch_alpha)
            ax.add_patch(plt.Rectangle((x0 + j * w + 0.006, 0.12 + l * 0.095), w - 0.012, 0.08, facecolor=fc, edgecolor=C["line"], alpha=alpha, transform=ax.transAxes))
    if label_patch and patch:
        l, j = patch
        ax.annotate(label_patch, xy=(x0 + j * w + w / 2, 0.12 + l * 0.095 + 0.04), xytext=(0.50, 1.0), textcoords="axes fraction",
                    fontsize=14, color=C["accent"], arrowprops=dict(arrowstyle="->", color=C["accent"]), alpha=patch_alpha)


def s_states(fig, c):
    ax = blank_ax(fig); tag(ax, x=0.66, y=1.04)
    grid(ax, alpha=c.prog(1, 1.0))
    tx_ = ["", "Columns: positions in the prompt.\nRows: the model's layers.",
           "Each box: the model's internal state\nat that position, after that layer —\na list of numbers, like running notes.",
           "The last box in the top row\nbecomes the answer."]
    if c.k >= 1:
        ax.text(0.71, 0.62, tx_[min(c.k, 3)], fontsize=15, va="top")


def s_patch(fig, c):
    ax = blank_ax(fig); tag(ax, x=0.66, y=1.04)
    patch = (4, 8) if c.k >= 1 else None
    grid(ax, patch=patch, patch_alpha=c.prog(1, 1.0), label_patch="copied from\nthe clean run")
    tx = [(0, "1. Run the corrupted prompt (Sam)."),
          (1, "2. Swap one box for the same box\n    from the clean run (Mia)."),
          (2, "3. Does the answer switch back\n    from “he” to “she”?"),
          (3, "Restoration: 0% = no change,\n100% = fully back to the clean answer.")]
    y = 0.98
    for k, s in tx:
        if c.k >= k:
            ax.text(0.71, y, s, fontsize=14, va="top", alpha=c.prog(k, 1.0), color=C["accent"] if k == 3 else C["ink"])
        y -= 0.13 + 0.03 * s.count("\n")


def layer_chart(fig, cats, upto, rect=(0.08, 0.24, 0.55, 0.55), title="patching the final position"):
    bx = fig.add_axes(rect)
    names = {"pronoun_resolution": ("pronouns (she / he)", C["accent"]), "entity_tracking": ("colours (red / blue)", C["accent2"])}
    xs = np.arange(NL + 1)
    for cat in cats:
        ys = np.array(D["resid_final"][cat])
        n = max(1, int(round(upto * len(xs))))
        bx.plot(xs[:n], ys[:n], "-o", color=names[cat][1], lw=3, label=names[cat][0])
    bx.set_xticks(xs, ["input"] + [str(i) for i in range(1, NL + 1)])
    bx.set_xlabel("after layer"); bx.set_ylim(-0.05, 1.08)
    bx.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    bx.set_ylabel("restoration"); bx.set_title(title, fontsize=13)
    bx.legend(frameon=False, fontsize=12, loc="upper left"); bx.spines[["top", "right"]].set_visible(False)
    return bx


def s_pronoun_result(fig, c):
    layer_chart(fig, ["pronoun_resolution"], c.span(2, 3) if c.k >= 2 else 0.0)
    tx = fig.add_axes([0.67, 0.24, 0.31, 0.55]); tx.axis("off")
    r = D["resid_final"]["pronoun_resolution"]
    if c.k >= 1:
        tx.text(0, 0.95, "Patching the box at “Mia”\nrestores 100% at every layer:\nthat's where the name is.", fontsize=14, va="top", color=C["muted"], alpha=c.prog(1, 1.0))
    if c.k >= 3:
        tx.text(0, 0.55, f"At the final position:\n{100 * r[1]:.0f}% after layer 1\n{pct(r[3])} after layer 3\n{pct(r[6])} after layer 6\n{pct(r[7])} after layer 7", fontsize=15, va="top", alpha=c.prog(3, 1.0))


def s_entity(fig, c):
    ax = blank_ax(fig)
    e = EX
    if c.k >= 1:
        ax.text(0.03, 0.88, e["clean_prompt"] + " ___", fontsize=14, family="DejaVu Sans Mono", alpha=c.prog(1, 1.0))
        ax.text(0.03, 0.80, e["corrupted_prompt"].replace(" blue ", " BLUE ") + " ___", fontsize=14, family="DejaVu Sans Mono", alpha=c.prog(1, 1.0), color=C["muted"])
    if c.k >= 2:
        q = c.prog(2, 1.0)
        ax.text(0.03, 0.62, f"Preference for “red” over “blue”:   red ball {e['clean']['logit_diff']:+.2f}    blue ball {e['corrupted']['logit_diff']:+.2f}",
                fontsize=17, alpha=q)
        ax.text(0.03, 0.52, "It still prefers “red” even when the ball was blue: it leans the right way, but never flips.", fontsize=15, color=C["accent2"], alpha=q)
    if c.k >= 3:
        ax.text(0.03, 0.34, "Across 50 colour pairs, the 9M model leans towards the mentioned colour every time,\nbut flips its answer in only one.", fontsize=15, va="top", alpha=c.prog(3, 1.0))
    ax.text(0.97, 0.03, "real answers from our 9M children's-story model", ha="right", fontsize=11, color=C["muted"], style="italic")


def s_entity_layers(fig, c):
    layer_chart(fig, ["pronoun_resolution", "entity_tracking"], 1.0 if c.k >= 1 else 0.5)
    tx = fig.add_axes([0.67, 0.24, 0.31, 0.55]); tx.axis("off")
    r = D["resid_final"]["entity_tracking"]
    if c.k >= 1:
        tx.text(0, 0.95, f"Colours: about {pct(max(r[1:7]))} or less\nuntil layer 6 …", fontsize=15, va="top", color=C["accent2"], alpha=c.prog(1, 1.0))
    if c.k >= 2:
        tx.text(0, 0.68, f"… then {pct(r[7])} after layer 7.", fontsize=15, va="top", color=C["accent2"], alpha=c.prog(2, 1.0))
    if c.k >= 3:
        tx.text(0, 0.45, "The colour arrives with almost\nno layers left to use it.", fontsize=15, va="top", alpha=c.prog(3, 1.0))


def s_heads(fig, c):
    H = np.array(D["heads_final_entity"])
    ax = fig.add_axes([0.08, 0.20, 0.38, 0.62])
    ax.imshow(H, cmap="Oranges", vmin=0, vmax=max(0.7, H.max()))
    ax.set_xticks(range(H.shape[1]), [str(h) for h in range(H.shape[1])]); ax.set_yticks(range(H.shape[0]), [str(l) for l in range(H.shape[0])])
    ax.set_xlabel("head"); ax.set_ylabel("layer (counting from 0)")
    l, h = np.unravel_index(H.argmax(), H.shape)
    if c.k >= 2:
        ax.add_patch(plt.Rectangle((h - 0.5, l - 0.5), 1, 1, fill=False, ec=C["bad"], lw=3, alpha=c.prog(2, 1.0)))
    tx = fig.add_axes([0.52, 0.20, 0.44, 0.62]); tx.axis("off")
    if c.k >= 1:
        tx.text(0, 0.92, "Patch one attention head at a time,\nat the final position (colour pairs).", fontsize=15, va="top", alpha=c.prog(1, 1.0))
    if c.k >= 2:
        tx.text(0, 0.62, f"One head, L{l}H{h}, restores {pct(H.max())}.", fontsize=18, va="top", weight="bold", color=C["bad"], alpha=c.prog(2, 1.0))
    if c.k >= 3:
        tx.text(0, 0.42, "Other models trained the same way\nuse a different single head\nin the same late layers.", fontsize=15, va="top", alpha=c.prog(3, 1.0))


def s_mistake(fig, c):
    bx = fig.add_axes([0.10, 0.24, 0.50, 0.52])
    vals = [D["legacy_mlp_all_positions"][0], D["mlp"]["changed"][0], D["mlp"]["final"][0]]
    lbl = ["patch every\nposition at once", "patch only the\nswapped word", "patch only the\nfinal position"]
    cols = [C["muted"], C["accent2"], C["accent"]]
    shown = [vals[0] * c.prog(1, 1.2), vals[1] * (c.prog(3, 1.2) if c.k >= 3 else 0), vals[2] * (c.prog(4, 1.2) if c.k >= 4 else 0)]
    bx.bar(range(3), shown, color=cols, width=0.6)
    for i, (v, s) in enumerate(zip(vals, shown)):
        if s > 0.9 * v:
            bx.text(i, v + 0.02, pct(v), ha="center", fontsize=15, weight="bold")
    bx.set_xticks(range(3), lbl, fontsize=12); bx.set_ylim(0, 1.1)
    bx.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    bx.set_title("restoration from the first MLP layer (all pair types)", fontsize=13); bx.spines[["top", "right"]].set_visible(False)
    tx = fig.add_axes([0.65, 0.24, 0.33, 0.52]); tx.axis("off")
    if c.k >= 1:
        tx.text(0, 0.95, "First analysis: “layer 0 is\nthe key circuit!”", fontsize=15, va="top", color=C["muted"], alpha=c.prog(1, 1.0))
    if c.k >= 2:
        tx.text(0, 0.68, "But patching every position\nalso puts the swapped word\nitself back.", fontsize=15, va="top", alpha=c.prog(2, 1.0))
    if c.k >= 5:
        tx.text(0, 0.30, "Layer 0 just passes the word\nalong. It is not reasoning.", fontsize=15, va="top", color=C["accent"], alpha=c.prog(5, 1.0))


def s_rules(fig, c):
    ax = blank_ax(fig)
    pts = ["Patch at specific positions: the swapped word, or the final position.",
           "Only use pairs whose prompts have the same number of tokens,\nso that positions line up.",
           "Check that a part matters by restoring it, not just by looking at it."]
    for i, s in enumerate(pts):
        if c.k >= i + 1:
            ax.text(0.04, 0.85 - i * 0.22, f"{i + 1}.  " + s, fontsize=19, va="top", alpha=c.prog(i + 1, 1.0))


def s_summary(fig, c):
    ax = blank_ax(fig)
    pts = ["Patching: run a corrupted prompt, copy in one internal state from the clean run,\nand see whether the right answer comes back.",
           "Pronoun information moves to the answer gradually, through the middle layers.",
           "Colour information arrives only in the last layer or two, through a single head,\nwhich helps explain why the model is weak at it.",
           "Patching everything at once misled us; patch specific positions on matched pairs."]
    for i, s in enumerate(pts):
        if c.k >= i:
            ax.text(0.04, 0.88 - i * 0.21, "•  " + s, fontsize=18, va="top", alpha=c.prog(i, 1.0))


SCENES = [
    Scene("Introduction", [
        "When a language model gives the right answer, how do we find out which parts inside it did the work?",
        "One of the most useful tools for this is called activation patching. In this video, we explain how it works, show what it revealed in our small story models, and describe a mistake we made with it, and how we fixed it.",
    ], s_intro),
    Scene("The question", [
        "Let's start with an example.",
        "Our small model, trained on children's stories, reads: one day, Mia was very happy, so. It then predicts the next word, she, with ninety seven percent probability.",
        "To do that, the model has to carry a piece of information, that Mia is a girl, from the word Mia all the way to the blank at the end.",
        "But where does that information travel? Through which layer, which part, at which position?",
    ], s_question),
    Scene("Two runs: clean and corrupted", [
        "Activation patching starts with two versions of the same prompt.",
        "In the second version, we swap just one word: Mia becomes Sam. Now the model predicts he, with ninety six percent probability.",
        "Everything else in the two prompts is identical, so the only difference is the information carried by that one word.",
        "We measure how much the model prefers she over he, using a score called the logit difference. It is strongly positive for the Mia version, and strongly negative for the Sam version.",
    ], s_two_runs),
    Scene("Inside the model: a grid of states", [
        "Now picture the inside of the model as a grid.",
        "Each column is one position in the prompt, and each row is one layer of the model. Our model has eight layers.",
        "Each box is the model's internal state at that position after that layer: a list of numbers, a bit like running notes that the model keeps as it reads.",
        "The box at the top right, at the last position after the last layer, is turned into the model's answer.",
    ], s_states),
    Scene("The patching experiment", [
        "Here is the experiment. We run the model on the corrupted prompt, the one with Sam.",
        "But at one chosen box, we replace the model's internal state with the state from the same box in the clean run, the one with Mia.",
        "Then we let the model carry on, and see whether its answer switches back from he towards she.",
        "If it switches back completely, we call that one hundred percent restoration: that box was carrying the information we care about. If nothing changes, the restoration is zero.",
    ], s_patch),
    Scene("Where the pronoun information travels", [
        "We did this for every box, and averaged over many pairs of prompts like this one.",
        "Patching the box at the word Mia restores the answer fully at every layer, which makes sense, because that is where the name is.",
        "The interesting question is the final position, where the answer is produced. Here the information arrives gradually.",
        "After layer one, almost nothing is restored. After layer three, about a third. After layer six, about seventy percent, and after layer seven, about ninety percent. So the pronoun information is moved to the answer step by step, through the middle layers.",
    ], s_pronoun_result),
    Scene("A harder question: colours", [
        "Now a harder kind of question.",
        "Mia has a red ball. She puts the ball in a box. Later, she opens the box and sees the. The answer should be red. In the corrupted version, the ball is blue.",
        "Here is something telling. For this pair, the model prefers red in both versions. When the ball is blue, its preference for red shrinks, but it never actually switches to blue.",
        "Across fifty colour questions like this, our model leans towards the mentioned colour every single time, but changes its answer in only one of them.",
    ], s_entity),
    Scene("The colour arrives too late", [
        "Patching shows why.",
        "For colours, almost nothing reaches the final position through the first six layers: at most about twenty percent.",
        "Then, after layer seven, it jumps to over eighty percent.",
        "The colour information arrives right at the end, with almost no layers left to use it. That helps explain why the model leans the right way but rarely changes its answer.",
    ], s_entity_layers),
    Scene("Finding the head that moves it", [
        "We can zoom in further, and patch one attention head at a time.",
        "This grid shows the restoration from each of the sixty four heads, at the final position, for the colour questions.",
        "A single head restores sixty four percent on its own. It sits in the seventh layer, which is labelled layer six here, because the labels count from zero. One head does most of the work of carrying the colour.",
        "When we trained the same kind of model again from different random starting weights, a different single head did this job, but always in the same late layers.",
    ], s_heads),
    Scene("Our mistake", [
        "Now for a mistake we made.",
        "In our first analysis, we patched every position at once, and found that the very first layer of the model restored about eighty nine percent of the answer. It looked like the key circuit.",
        "But patching every position at once also copies in the swapped word itself. Of course the answer comes back: we had simply put Mia back into the prompt.",
        "When we patched only at the swapped word, the first layer restored ninety four percent.",
        "But when we patched only at the final position, it restored just eleven percent.",
        "So the first layer does not do any reasoning. It mostly just passes each word along to the rest of the model.",
    ], s_mistake),
    Scene("Rules we now follow", [
        "That mistake taught us some rules.",
        "First, patch at specific positions, either the swapped word or the final position, and never everywhere at once.",
        "Second, only compare prompts with the same number of tokens, so that positions line up. Some of our original pairs had different lengths, which quietly misaligned the comparison.",
        "And third, show that a part matters by restoring it, not just by looking at what it does.",
    ], s_rules),
    Scene("Summary", [
        "To sum up. Activation patching runs a corrupted prompt, copies in one internal state from the clean run, and checks whether the right answer comes back.",
        "In our story model, pronoun information moves to the answer gradually, through the middle layers.",
        "Colour information arrives only in the last layer or two, carried by a single head, which helps explain why the model is weak at colour questions.",
        "And patching everything at once misled us, so we now patch specific positions, on carefully matched pairs.",
    ], s_summary),
]

if __name__ == "__main__":
    build("patching", SERIES, SCENES, poster_at=8.0)
