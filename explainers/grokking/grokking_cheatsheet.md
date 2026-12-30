# Grokking: from memorising to understanding — cheat sheet

Explainer video for §7 of the site (https://seshuthota.github.io/tiny-llm/). Narration: `explainers/grokking/narration.py`; scenes: `explainers/grokking/remotion/src/Video.tsx`.

## Key numbers and sources

- Data: `scripts/videos/data/grok.json`. Task: (a + b) mod 97; 3293 of 9409 pairs (35%) for training; 2 layers, d_model 128, 4 heads, weight decay 1.0.
- Accuracy: step 200 train 100%, new questions 26.8%; step 1,000 new questions 99.8%; step 1,400 100%. Dips at steps 3,400 and 6,400 (train and test together).
- Circle view: embeddings projected onto the cos/sin plane of frequency k = 11 (+1 turns 11/97 of a circle); each checkpoint is scaled to fit.
- Main frequencies: 11, 18, 19, 22, 36; their share of embedding power 11.8% at the start → 60.1% at the end; 21.1% at step 200 → 30.7% at step 800.
- Ablation (input embeddings): remove the 5 main frequencies → 1.6%; remove 5 random → 100.0%; keep only 8 key frequencies of 48 → 99.9%; chance = 1/97.
- The question grid in section 4 is an illustration of the 35/65 split (not the actual split).

## Spoken script


### 1 · Grokking

Sometimes a model that seems to have only memorised its training examples suddenly starts to understand the rule behind them.

Researchers call this grokking. In this video, we watch it happen in a tiny model that we trained, and we look inside to see what changed.


### 2 · Memorising versus understanding

Imagine two students preparing for a maths test.

The first student, student A, memorises the answers to every practice question.

Student B learns the method for solving them.

On the practice questions, both get everything right. You cannot tell them apart.

But on new questions, student A fails, while student B still gets them right. New questions are the real test of understanding.


### 3 · The task: clock arithmetic

Our model's task is a kind of arithmetic that you already know from clocks.

If it is nine o'clock and you add five hours, you do not get fourteen o'clock. You go round the clock face, and land on two o'clock.

When you pass twelve, you wrap around and start again.

Our task works the same way, but with ninety seven positions instead of twelve. For example, forty five plus seventy one is one hundred and sixteen.

That is past ninety seven, so we wrap around: one hundred and sixteen minus ninety seven is nineteen.

The model is shown forty five plus seventy one, and has to answer nineteen.


### 4 · Practice questions and new questions

How many questions are there?

Each of the two numbers can be anything from zero to ninety six, so there are ninety seven times ninety seven, which is nine thousand four hundred and nine possible questions.

We show the model only thirty five percent of them during training. The other sixty five percent are kept hidden, and used as new questions to test it.

The model is tiny: just two layers. Each number is stored inside it as a list of one hundred and twenty eight values, which the model learns.


### 5 · First, it memorises

Here is what happens during training. The gold line is accuracy on the practice questions, and the blue line is accuracy on the new questions.

Very quickly, by step two hundred, the model gets every practice question right.

But on new questions, it gets only about a quarter right. Like student A, it has memorised the practice set without learning the rule.

If we stopped training here, we would conclude that the model cannot learn clock arithmetic.


### 6 · Then, suddenly, it understands

But we kept training.

There is a brief wobble around step six hundred. Then something remarkable happens.

Between step six hundred and step one thousand, accuracy on new questions shoots up to almost one hundred percent.

By step one thousand four hundred, the model answers every one of the new questions correctly.

Without seeing a single extra example, it now answers questions it has never seen. This sudden jump is what we call grokking.


### 7 · Looking inside: numbers on a circle

So what changed inside the model?

Remember that each number is stored as a list of one hundred and twenty eight values.

We can look for patterns in how the ninety seven numbers are arranged relative to each other.

Here are all ninety seven numbers, at each saved stage of training, viewed from one particular angle that we will explain in a moment. At the start, they are a random cloud.

By step one thousand, exactly when accuracy jumps, the numbers have arranged themselves into a circle.

And the circle stays for the rest of training. The model has built itself a clock face.

The accuracy chart shows two brief dips later on, around steps three thousand four hundred and six thousand four hundred.

Accuracy on the practice questions dips at the same moments, so these are short bursts of unstable training. The model recovers within a few hundred steps.


### 8 · Why a circle helps

Why would a circle help with clock arithmetic?

Look at the numbers zero, one, two and three. Each step of plus one moves the same distance around the circle. In this view, every plus one is a turn of eleven steps, out of ninety seven steps in a full circle.

That means adding two numbers is the same as adding two turns: turn by the first number, then turn by the second.

And going past ninety seven simply means going round the circle again. The wrap-around comes for free.


### 9 · Clock speeds

In fact, the model does not use just one circle. It uses several, each turning at a different speed.

A speed of one means going round once over all ninety seven numbers. A speed of eleven means going round eleven times. We call these speeds frequencies.

Here is how much of the numbers' storage is taken up by each frequency, over training. At the start, it is spread evenly, with no pattern.

As training goes on, five frequencies take over: eleven, eighteen, nineteen, twenty two, and thirty six.

Together, these five frequencies go from about twelve percent of the storage at the start, to about sixty percent by the end.


### 10 · Proof: remove the circles

Is the model really using these circles? We can test it directly, by editing the stored numbers.

With everything intact, the model answers all of the new questions correctly.

If we remove just the five main frequencies from how the numbers are stored, accuracy collapses to under two percent, which is about the same as guessing.

If instead we remove five random frequencies, nothing changes at all.

And if we remove everything except eight key frequencies, out of forty eight, the model still gets almost every new question right. Those few circles are the solution.


### 11 · Why so sudden?

Why does the understanding appear so suddenly, after memorising first?

We do not fully know, but our data gives a clue.

The dashed green line shows how much of the storage the five main frequencies take up.

It was already growing during the memorisation phase, from about twenty one percent at step two hundred to about thirty one percent at step eight hundred, before accuracy on new questions jumped.

During training we also applied a strong pull towards keeping the model's values small, called weight decay. Researchers think this pull gradually favours the compact, general rule over a bulky memorised list, until the rule takes over.


### 12 · Summary

To sum up. We trained a tiny model on clock arithmetic with ninety seven positions, showing it only thirty five percent of the questions.

By step two hundred, it had memorised them, but it failed on new questions.

Then, between steps six hundred and one thousand, it suddenly started getting new questions right. That is grokking.

Inside, the numbers arranged themselves on circles, so that adding numbers became turning around a clock face.

And removing just five of forty eight frequencies breaks it, while keeping only eight is enough to make it work.
