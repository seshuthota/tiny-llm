# Still learning after the test goes flat — cheat sheet

Explainer video for §2 of the site (https://seshuthota.github.io/tiny-llm/). Narration: `explainers/stories/narration.py`; scenes: `explainers/stories/remotion/src/Video.tsx`.

## Key numbers and sources

- Data: `scripts/videos/data/story.json` (baseline-9m-s42 at 4M/12M/50M/100M tokens; 50 prompts; judge 1 and judge 2; 50 real TinyStories as reference).
- Diagnostic accuracy: 84.0% at 12M → 86.0% at 100M; validation loss 2.48 → 1.69 over the same stretch.
- Judge 1 overall: 1.10 / 2.08 / 2.82 / 3.02; judge 2: 1.20 / 2.08 / 2.79 / 2.92; real stories 4.38.
- Final model vs real stories — grammar 4.34/4.82, coherence 2.50/4.44, consistency 3.00/4.94, creativity 2.22/3.30.
- The example opening ("There was a small dog…") was picked because the change is easy to see; the video says it is one of the clearest, not a typical one, and shows the 50-prompt averages.
- From REPORT.md §5: loss on a character's name when it reappears falls 3.72 → 1.59 nats (12M → 100M); validation loss ranks the 7 final models like the judges (ρ = −1.0 judge 1, −0.86 judge 2).

## Spoken script


### 1 · Has it stopped learning?

When a model stops improving on our tests, has it really stopped learning?

In this video, we follow one small model through training, and read the stories it writes at four different stages, to find out.


### 2 · The model

First, the model.

It has nine million parameters, which is tiny by modern standards.

It was trained on a collection called TinyStories: simple children's stories, written specially to help train very small models.

During training, we saved copies of the model at many stages, so that we can go back and look at it at any point.


### 3 · The puzzle

To check what the model has learned, we wrote a test of two hundred short questions, covering skills like working out who she refers to, or what happens after an event.

On this test, accuracy rises quickly, and then goes flat after about twelve million tokens of training. From there to the end, at one hundred million tokens, it only creeps from eighty four to eighty six percent.

And yet the loss, the model's own measure of how well it predicts text, keeps falling the whole time.

So what is the model learning during that long flat stretch? Or has it really stopped?


### 4 · Asking a judge

To find out, we asked the model to write stories, and had them graded.

We gave it the same fifty story openings at four stages of training.

We mixed in stories from six other models, and fifty real stories from TinyStories itself, as a reference.

Then we shuffled everything, and hid which model wrote which story.

An AI judge scored every story from one to five, on grammar, on coherence, meaning whether it makes sense, on consistency, meaning whether characters and facts stay the same, and on creativity.

Later, a second AI judge scored all of them again, as a check.


### 5 · After 4 million tokens

Here is one story opening, written by the model at each stage. We picked this one because the change is especially easy to see. It is one of the clearest examples, not a typical one.

The opening is: there was a small dog who lived in a big house. Every morning, the dog. After four million tokens of training, here is how the model continues.

It knows many words, and some pieces of grammar. But the sentences do not make sense, and characters like a caterpillar and a bear appear out of nowhere. The judge gives it one out of five on everything.


### 6 · After 12 million tokens

After twelve million tokens, around where our test went flat.

Now the sentences are proper sentences, and there is a dog, a park, and a new friend.

But the story is muddled. The dog plays with the dog, and the dog gives the dog a new name. It is hard to tell who is who. The judge's average is two and a quarter.


### 7 · After 50 million tokens

After fifty million tokens.

Now there is a real story shape: an adventure, a walk in the woods, and dialogue.

But the characters still slip. The dog turns into a cat, and then we get the cat and the cat. The judge's average is three.


### 8 · After 100 million tokens

And after one hundred million tokens, at the end of training.

Now it is a coherent little story. The dog finds a broken door and is sad. A girl offers to help. They fix it together, with glue and a new knob, and the dog thanks her.

There is a problem, a helper, and a solution, and the characters stay the same throughout. The judge's average is four and a quarter.


### 9 · Across all fifty openings

That was one example. Here are the averages over all fifty story openings.

The first judge's average rises from about one point one after four million tokens, to two point one after twelve million, to two point eight after fifty million, and to three point zero at the end.

The second judge, scoring the same stories without seeing the first judge's scores, gives almost the same numbers.

For comparison, real TinyStories stories score about four point four. So there is still a big gap.

Meanwhile, accuracy on our two hundred questions barely moved after twelve million tokens. The stories kept getting better long after the test went flat.


### 10 · Why the test went flat

Why did our test stop showing progress?

It checks a few specific skills, such as working out who she refers to, or what happens after an event.

Once the model has learned those skills, the test has nothing more to measure.

But the model keeps getting better at things the test does not check: using rare words, remembering characters, and keeping a story on track.

For example, when a character's name comes back later in a story, the model's surprise at that name falls from three point seven two to one point five nine, between twelve and one hundred million tokens.


### 11 · Where the gaps are

Where is the model still weak?

Here are the judge's scores for the model at the end of training, on each of the four qualities.

And here are the scores for real TinyStories stories.

Grammar is the closest to real stories. Coherence and creativity get the lowest scores, and consistency is also far behind. The model can write correct sentences more easily than a story that hangs together, or one that surprises.


### 12 · The lesson

So what is the lesson?

A flat score on a test does not mean the model has stopped learning. It may simply mean that the test has run out of things to measure.

Narrow tests are useful for finding specific skills, but to track overall progress, it helps to measure broadly, for example by reading and judging what the model actually writes.

And in our experiments, the plain loss turned out to be a good guide: it ranked our seven final models in nearly the same order as the judges did.


### 13 · Summary

To sum up. Our diagnostic test stopped improving after about twelve million tokens.

But the same story opening went from nonsense, to a muddled story, to a short, coherent story with a problem and a solution.

Two AI judges agree that average quality rose from about one to about three out of five.

The test had saturated, while the model kept on learning things that the test does not measure.
