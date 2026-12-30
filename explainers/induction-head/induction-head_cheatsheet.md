# What is an induction head? — cheat sheet

Explainer video for §6 of the site (https://seshuthota.github.io/tiny-llm/). Narration: `explainers/induction-head/narration.py`; scenes: `explainers/induction-head/remotion/src/Video.tsx`.

## Key numbers and sources

- Data: `scripts/videos/data/induction.json` (from `runs/local-24m-py20-s42`, head **L4H2**).
- Ablation (mean-ablation of each head's output, 96 natural-text sequences): copying score on prose 0.99 → 0.32 with the top 3 heads (L4H2, L4H4, L9H1) removed; 0.99 with 3 random heads removed.
- Random-token copying: top-1 accuracy 11.5% intact, 0.0% with the top 3 heads removed, 14.7% with 3 random heads removed.
- Copying score = loss on a segment the first time minus loss on its repeat (nats); threshold used on the site: 0.3.
- The example name, its token pieces and their probabilities are real model output; the token-grid pictures of attention are real attention rows of the head.

## Spoken script


### 1 · Copying from earlier text

This video explains one of the first tricks that a language model learns: copying from earlier in the text.

Researchers call the part of the model that does this an induction head.

We will build up the idea step by step, starting from the very basics, and then look inside a real model that we trained, to watch this part appear.


### 2 · A model guesses the next token

First, what does a language model actually do?

It reads some text, and guesses what comes next. That is the only thing it is trained to do.

Here is a real example from our small model. Given the words, yesterday I walked my dog to the, it gives every possible next word a probability.

Park gets the highest probability, followed by beach, forest, and house. Unlikely words get almost nothing.

During training, the model sees hundreds of millions of examples like this, and after each one it is nudged, very slightly, towards better guesses.


### 3 · Text is read as tokens

Next, the model does not read whole words.

It reads small pieces of text called tokens. Common words are usually a single token, while rare words are split into several pieces.

Here is a test sentence, split exactly the way our model sees it.

Notice the dog's name, Fizzlewick. We made this name up, so the model is very unlikely to have seen it during training. It is split into five pieces: F, izz, le, w, and ick.

The model has to predict these pieces one at a time, from left to right.


### 4 · A puzzle

Now here is the puzzle.

The first time the name appears, the model cannot know how it continues. After the letter F, it gives the correct next piece a chance of less than one in a thousand. That piece is izz.

But the second time, after the words, I took F, it gives izz a chance of ninety four percent. The other pieces of the name jump too, to between seventy two and ninety nine percent.

So the model has learned something useful: a name that appeared earlier can be copied. The question is, how does it do that?


### 5 · Attention: looking back

To answer that, we need one more idea, called attention.

When the model works out its guess at one position, it is allowed to look back at all of the earlier tokens, and decide how much each of them matters right now.

You can picture this as arrows pointing back from the current token. A thicker arrow means more attention.

The model has many separate attention units, called heads, working side by side, and each head learns its own habit of where to look. Our model has ten layers with eight heads in each, so eighty heads in total.


### 6 · The induction rule

An induction head is a head with one particular habit.

At each position, it looks for an earlier place where the current token appeared before.

Then, instead of looking at that earlier copy itself, it looks at the token that came right after it.

That following token is a very good guess for what comes next now. In short: if A was followed by B before, and A appears again, guess B.

Here is the real attention of one head in our model, called layer four, head two, at the second F in our sentence. Ninety five percent of its attention goes to izz, the token that followed the first F. That is exactly the induction rule.


### 7 · A cleaner test: repeated gibberish

But how can we be sure that the model is really copying?

With real words, it might partly be using meaning, or common spelling patterns. So researchers use a cleaner test.

We take eight random tokens, which make no sense together.

Then we repeat them. The first time through, nothing can be predicted, because the tokens are random.

But the second time through, every token can be predicted, by copying from the first time. So any success in the second half can only come from copying.


### 8 · The head on gibberish

Here is what layer four, head two, does with exactly this random sequence.

This grid shows its attention. Each row is a position doing the looking, and each column is an earlier position being looked at. Darker squares mean more attention.

In the second half, there is a clear diagonal stripe, sitting one step to the right of where the same token appeared before. That stripe is the induction rule in action: each token looks at the token that followed its earlier copy.

Where the head has nothing useful to do, much of its attention rests on the very first token. That is a common habit of attention heads, and it is harmless.


### 9 · Watching it form in training

Now let's watch this head form during training.

We saved a copy of the model every thirty million tokens of training text. At the very start, the model is random, and this head shows no pattern at all.

After thirty million tokens there is still almost nothing.

Then, between thirty and ninety million tokens, the stripe appears quite quickly.

After that, it keeps sharpening slowly for the rest of training.

On the right, we measure the same thing as a number: the average attention that the head pays to the right earlier token. It rises from about two percent at the start, to forty three percent at sixty million tokens, and to about eighty percent by the end.


### 10 · Looking is not copying

One honest caveat.

Looking at the right place is not the same as copying it perfectly. On random tokens, the model's top guess is correct only about fifteen percent of the time at the end, even though this head looks at the right token about eighty percent of the time.

Random tokens are much harder to copy than real words, partly because many of them are rare pieces that the model almost never needs to write.

Still, fifteen percent is far above pure chance, which is one in sixteen thousand.


### 11 · Proof: switch the heads off

So far we have seen that the head looks at the right place. But does the model actually depend on it?

To find out, we switch heads off and see what breaks. Switching off means replacing a head's output with its average output, so it can no longer pass along anything about the text in front of it.

We switched off the three strongest induction heads together.

As a fair comparison, we also switched off three heads chosen at random.

With all heads working, the model's top guess for the second copy of random tokens is right about eleven percent of the time in this test. With the three induction heads off, that drops to almost zero. With three random heads off, nothing is lost.

Ordinary text tells the same story.

Real text also gets easier to predict when a passage repeats. With the three induction heads off, most of that benefit disappears too: between sixty eight and seventy seven percent of it, depending on the kind of text.


### 12 · Summary

To sum up. A language model guesses the next token.

Attention lets it look back at earlier tokens, and each head develops its own habit of where to look.

An induction head has learned one specific habit: find where the current token appeared before, and look at what came next.

In our model, this habit forms fairly quickly, between about thirty and ninety million tokens of training.

And if we switch off just three of these heads, the model largely loses its ability to copy. Researchers think heads like these are one of the building blocks behind how larger models make use of long passages of text.
