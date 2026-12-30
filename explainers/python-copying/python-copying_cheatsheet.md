# Does code teach a model to copy? — cheat sheet

Explainer video for §11 of the site (https://seshuthota.github.io/tiny-llm/). Narration: `explainers/python-copying/narration.py`; scenes: `explainers/python-copying/remotion/src/Video.tsx`.

## Key numbers and sources

- Data: `scripts/videos/data/extension.json` (runs `local-24m-py20-s42/s43`, `local-24m-py0-s42/s43`, results in `results/extension/`).
- Tokens to reach a copying score of 0.3: local-24m-py20-s42 35.9M, local-24m-py20-s43 35.5M, local-24m-py0-s42 34.6M, local-24m-py0-s43 39.3M.
- Verdict: Python in the mix did not make copying appear sooner (all four crossed at 35–39M tokens).
- What Python did change: the share of generated code that parses as valid Python (see `parse_rate` in the data file); valid is not the same as correct.

## Spoken script


### 1 · The question

In the video on induction heads, we saw how a language model learns to copy from earlier in the text, using parts called induction heads.

Our larger model, with twenty four million parameters, copies far better than the small models we trained on children's stories.

That larger model was trained on three kinds of text: textbook-style writing, web pages, and computer code written in a language called Python. So a natural question is: was it the code that taught it to copy?


### 2 · Why code was a reasonable guess

Here is why that seemed likely.

Here is a tiny piece of Python, written for this video. It adds up a list of prices.

Notice how the same names come back again and again. The word total appears four times, and the word price appears twice.

To predict code well, a model has to copy names exactly from earlier in the text. So code should give a model lots of practice at copying.


### 3 · A fair test

The way to test this is to train two groups of models, and change only one thing between them.

Group A is trained on the same mix as before: eighty percent ordinary prose, and twenty percent Python code.

Group B is trained on prose only, with no Python at all.

Everything else is kept the same: the same model size, the same training method, and the same amount of text, three hundred and sixty million tokens.

We trained each group twice, starting from different random weights each time. That makes four runs in total, and it shows us how much results vary just by chance.


### 4 · Writing the rules first

Before any run finished, we wrote down exactly what would count as a yes. This stops us from moving the goalposts after we see the results.

Rule one: Python makes copying start faster, if the Python group reaches a copying threshold at least thirty million tokens sooner, in both of its runs.

Rule two: Python makes copying stronger, if the final gap between the two groups is bigger than the gap between two runs of the same group.

If neither rule is met, the answer is no.


### 5 · How we measure copying

To measure copying on ordinary prose, we use a simple trick.

We take a passage of real text, and show it to the model twice. We then measure how well the model predicts the second copy.

As a comparison, we also show the model the same words in a shuffled order first, and again measure the second half.

Our copying score is how much easier the second half is after the real passage than after the shuffled one.

The words are the same either way, so any difference can only come from copying in the right order. The score is measured in a unit called nats, which tracks how much less surprised the model is.

We count a model as having started to copy once its score passes zero point three.


### 6 · The race

Here are the four runs, side by side. Blue lines are the Python group, and green lines are the group with no Python.

At first, none of them copy at all.

Then, at almost exactly the same moment, all four start to copy, and they keep improving together for the rest of training.

The dots show where each run crossed the threshold: between about thirty five and thirty nine million tokens, for both groups.


### 7 · The verdict

So, what do the rules say?

For rule one, the Python group was one point three million tokens slower in the first pair of runs, and three point seven million tokens faster in the second. We needed thirty million tokens faster, in both. So rule one fails.

For rule two, we compare the final copying scores. They are nearly identical.

The gap between the two groups is just zero point zero two, which is smaller than the gap between two runs of the same group. So rule two fails too.

The answer is no. Python code neither speeds up nor strengthens copying in prose.


### 8 · The same machinery inside

We can also look inside each model, using the test from the induction head video: switch off the strongest copying heads, and see what breaks.

In every one of the four runs, switching off just three heads removes most of the copying, between fifty seven and ninety one percent depending on the run and the kind of text. Switching off three random heads changes almost nothing.

So a model that has never seen any code builds the same kind of copying circuit. Interestingly, where the circuit ends up, in layer four or in layers six and seven, depends on the random starting weights, not on whether Python was in the training text.


### 9 · What Python does change

So does Python make any difference at all? Yes, for code itself.

We asked each model to finish a short Python function. The model trained without Python simply writes three backticks, the symbol that ends a block of code in a web page, and stops.

The model trained with Python writes something that looks like code.

About a quarter of the Python group's answers are valid Python that a computer can read. For the group without Python, it is zero.

But valid is not the same as correct. This function, for example, does not actually reverse anything. These are small models, and their code is mostly nonsense in the right shape.


### 10 · A small hint

There is one more small difference.

On the test with repeated random tokens, the Python group copies slightly better in both of its runs.

But with only two runs per group, this is a hint worth testing further, not a result we can rely on.


### 11 · The real surprise

The biggest surprise came from comparing these runs with our earlier cloud run.

That run used exactly the same model, and exactly the same mix of text with twenty percent Python. Here it is in grey. It did not pass the copying threshold until about two hundred and twenty nine million tokens.

The new runs passed it after about thirty six million tokens, roughly six times sooner. What changed was how the model was trained, along with the order in which it saw the text. How it was trained is the subject of the video on DiLoCo.


### 12 · Summary

To sum up.

We guessed that code, with all its repeated names, teaches a model to copy. We tested it fairly, with and without Python, two runs each, and wrote the rules down first.

Both groups started copying at the same time, just as strongly, using the same kind of three-head circuit.

Python does teach a model to write Python, at least a little.

But the much bigger difference came from how the model was trained, not from what it read.
