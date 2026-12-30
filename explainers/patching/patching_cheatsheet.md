# Activation patching: finding where the answer travels — cheat sheet

Explainer video for §4 of the site (https://seshuthota.github.io/tiny-llm/). Narration: `explainers/patching/narration.py`; scenes: `explainers/patching/remotion/src/Video.tsx`.

## Key numbers and sources

- Data: `scripts/videos/data/patching.json` (baseline-9m-s42 (9M parameters, 8 layers, 8 heads per layer, 100M tokens of TinyStories); 165 length-matched pairs).
- Pronoun example: "One day, Mia was very happy, so" → she 96.6%; "One day, Sam was very happy, so" → he 95.6%; logit difference +5.79 vs -5.37.
- Restoration at the final position (pronouns), after layer 0..8: 0.00, 0.00, 0.01, 0.33, 0.48, 0.51, 0.70, 0.90, 1.00.
- Restoration at the name position (pronouns): 1.00, 0.99, 0.99, 0.66, 0.49, 0.46, 0.26, 0.01, 0.00 — full early, falling later (the information moves on). The old matplotlib script said "fully at every layer"; that was wrong and is corrected here.
- Colours at the final position: 0.00, 0.13, 0.15, 0.15, 0.15, 0.12, 0.20, 0.84, 1.00; colour example logit difference +1.10 (red ball) vs +0.46 (blue ball).
- Best single head for colours: L6H3, 63.5% restoration.
- First-layer MLP: all positions at once 89.3% (the old, misleading method); swapped word only 94.0%; final position only 11.2%.
- From REPORT.md: leans toward the mentioned colour in 50/50 pairs but flips in 1/50; other seeds use a different single late head.

## Spoken script


### 1 · Activation patching

When a language model gives the right answer, how do we find out which parts inside it did the work?

One of the most useful tools for this is called activation patching. In this video, we explain how it works, show what it revealed in our small story models, and describe a mistake we made with it, and how we fixed it.


### 2 · The question

Let's start with an example.

Our small model, trained on children's stories, reads: one day, Mia was very happy, so. It then predicts the next word, she, with ninety seven percent probability.

To do that, the model has to carry a piece of information, that Mia is a girl, from the word Mia all the way to the blank at the end.

But where does that information travel? Through which layer, which part, at which position?


### 3 · Two runs: clean and corrupted

Activation patching starts with two versions of the same prompt.

In the second version, we swap just one word: Mia becomes Sam. Now the model predicts he, with ninety six percent probability.

Everything else in the two prompts is identical, so the only difference is the information carried by that one word.

We measure how much the model prefers she over he, using a score called the logit difference. It is strongly positive for the Mia version, and strongly negative for the Sam version.


### 4 · Inside the model: a grid of states

Now picture the inside of the model as a grid.

Each column is one position in the prompt, and each row is one layer of the model. Our model has eight layers.

Each box is the model's internal state at that position after that layer: a list of numbers, a bit like running notes that the model keeps as it reads.

The box at the top right, at the last position after the last layer, is turned into the model's answer.


### 5 · The patching experiment

Here is the experiment. We run the model on the corrupted prompt, the one with Sam.

But at one chosen box, we replace the model's internal state with the state from the same box in the clean run, the one with Mia.

Then we let the model carry on, and see whether its answer switches back from he towards she.

If it switches back completely, we call that one hundred percent restoration: that box was carrying the information we care about. If nothing changes, the restoration is zero.


### 6 · Where the pronoun information travels

We did this at every layer, for the box at the word Mia and the box at the final position, and averaged over many pairs of prompts like this one.

Patching the box at the word Mia restores the answer fully in the first layers, which makes sense, because that is where the name is. In later layers it restores less and less, because by then the information has already moved on.

The interesting question is the final position, where the answer is produced. Here the information arrives gradually.

After layer one, almost nothing is restored. After layer three, about a third. After layer six, about seventy percent, and after layer seven, about ninety percent. So the pronoun information is moved to the answer step by step, through the middle layers.


### 7 · A harder question: colours

Now a harder kind of question.

Mia has a red ball. She puts the ball in a box. Later, she opens the box and sees the. The answer should be red. In the corrupted version, the ball is blue.

Here is something telling. For this pair, the model prefers red in both versions. When the ball is blue, its preference for red shrinks, but it never actually switches to blue.

Across fifty colour questions like this, our model leans towards the mentioned colour every single time, but changes its answer in only one of them.


### 8 · The colour arrives too late

Patching shows why.

For colours, almost nothing reaches the final position through the first six layers: at most about twenty percent.

Then, after layer seven, it jumps to over eighty percent.

The colour information arrives right at the end, with almost no layers left to use it. That helps explain why the model leans the right way but rarely changes its answer.


### 9 · Finding the head that moves it

We can zoom in further, and patch one attention head at a time.

This grid shows the restoration from each of the sixty four heads, at the final position, for the colour questions.

A single head restores sixty four percent on its own. It sits in the seventh layer, which is labelled layer six here, because the labels count from zero. One head does most of the work of carrying the colour.

When we trained the same kind of model again from different random starting weights, a different single head did this job, but always in the same late layers.


### 10 · Our mistake

Now for a mistake we made.

In our first analysis, we patched every position at once, and found that the very first layer of the model restored about eighty nine percent of the answer. It looked like the key circuit.

But patching every position at once also copies in the swapped word itself. Of course the answer comes back: we had simply put Mia back into the prompt.

When we patched only at the swapped word, the first layer restored ninety four percent.

But when we patched only at the final position, it restored just eleven percent.

So the first layer does not do any reasoning. It mostly just passes each word along to the rest of the model.


### 11 · Rules we now follow

That mistake taught us some rules.

First, patch at specific positions, either the swapped word or the final position, and never everywhere at once.

Second, only compare prompts with the same number of tokens, so that positions line up. Some of our original pairs had different lengths, which quietly misaligned the comparison.

And third, show that a part matters by restoring it, not just by looking at what it does.


### 12 · Summary

To sum up. Activation patching runs a corrupted prompt, copies in one internal state from the clean run, and checks whether the right answer comes back.

In our story model, pronoun information moves to the answer gradually, through the middle layers.

Colour information arrives only in the last layer or two, carried by a single head, which helps explain why the model is weak at colour questions.

And patching everything at once misled us, so we now patch specific positions, on carefully matched pairs.
