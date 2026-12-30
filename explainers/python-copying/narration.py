"""Narration for "Does code teach a model to copy?" (site section 11), one line per beat.

Numbers: scripts/videos/data/extension.json (scripts/videos/extension_data.py, from runs/local-24m-*,
results/extension/*.json and the Track 2 run). See python-copying_cheatsheet.md.
"""

VOICE = "af_heart"
THEME = "light"
CAPTIONS = True

SECTIONS = {
    "in1": "1 · The question",
    "wh1": "2 · Why code was a reasonable guess",
    "fa1": "3 · A fair test",
    "ru1": "4 · Writing the rules first",
    "me1": "5 · How we measure copying",
    "ra1": "6 · The race",
    "ve1": "7 · The verdict",
    "ma1": "8 · The same machinery inside",
    "py1": "9 · What Python does change",
    "hi1": "10 · A small hint",
    "sp1": "11 · The real surprise",
    "sm1": "12 · Summary",
}

LINES = {
    "in1": "[In the video on induction heads], we saw how a language model [learns to copy from earlier in the text], "
           "using parts called [induction heads].",
    "in2": "[Our larger model], with twenty four million parameters, [copies far better] than [the small models we "
           "trained on children's stories].",
    "in3": "That larger model was trained on [three kinds of text]: [textbook-style writing], [web pages], and "
           "[computer code] written in [a language called Python]. <0.3> So a natural question is: [was it the code that "
           "taught it to copy]? <0.5>",
    "wh1": "[Here is why that seemed likely].",
    "wh2": "Here is [a tiny piece of Python], written for this video. [It adds up a list of prices].",
    "wh3": "Notice how [the same names come back again and again]. [The word total appears four times], and [the word "
           "price appears twice].",
    "wh4": "To predict code well, [a model has to copy names exactly] [from earlier in the text]. So [code should give a "
           "model lots of practice at copying].",
    "fa1": "[The way to test this] is to [train two groups of models], and [change only one thing between them].",
    "fa2": "[Group A] is trained on the same mix as before: [eighty percent ordinary prose], and [twenty percent "
           "Python code].",
    "fa3": "[Group B] is trained on [prose only], with [no Python at all].",
    "fa4": "[Everything else is kept the same]: [the same model size], [the same training method], and [the same "
           "amount of text], three hundred and sixty million tokens.",
    "fa5": "We [trained each group twice], [starting from different random weights each time]. That makes [four runs "
           "in total], and it shows us [how much results vary just by chance].",
    "ru1": "[Before any run finished], we [wrote down exactly what would count as a yes]. This stops us from [moving "
           "the goalposts] after we see the results.",
    "ru2": "[Rule one]: Python makes [copying start faster], if the Python group [reaches a copying threshold at least "
           "thirty million tokens sooner], [in both of its runs].",
    "ru3": "[Rule two]: Python makes [copying stronger], if [the final gap between the two groups] is [bigger than the "
           "gap between two runs of the same group].",
    "ru4": "[If neither rule is met, the answer is no]. <0.4>",
    "me1": "[To measure copying on ordinary prose], we use [a simple trick].",
    "me2": "We take [a passage of real text], and [show it to the model twice]. We then [measure how well the model "
           "predicts the second copy].",
    "me3": "As a comparison, we also show the model [the same words in a shuffled order first], and [again measure the "
           "second half].",
    "me4": "[Our copying score] is [how much easier the second half is] [after the real passage than after the shuffled "
           "one].",
    "me5": "[The words are the same either way], so [any difference can only come from copying] [in the right order]. "
           "The score is measured in [a unit called nats], which tracks [how much less surprised the model is].",
    "me6": "We count a model as having started to copy [once its score passes zero point three].",
    "ra1": "[Here are the four runs, side by side]. [Blue lines are the Python group], and [green lines are the group "
           "with no Python].",
    "ra2": "[At first, none of them copy at all].",
    "ra3": "Then, [at almost exactly the same moment], [all four start to copy], and they [keep improving together] for "
           "the rest of training.",
    "ra4": "[The dots show where each run crossed the threshold]: [between about thirty five and thirty nine million "
           "tokens], [for both groups]. <0.5>",
    "ve1": "[So, what do the rules say]? <0.4>",
    "ve2": "For rule one, the Python group was [one point three million tokens slower] [in the first pair of runs], and "
           "[three point seven million tokens faster] in the second. [We needed thirty million tokens faster, in both]. "
           "[So rule one fails].",
    "ve3": "For rule two, we [compare the final copying scores]. [They are nearly identical].",
    "ve4": "[The gap between the two groups] is just zero point zero two, which is [smaller than the gap between two "
           "runs of the same group]. [So rule two fails too]. <0.4>",
    "ve5": "[The answer is no]. Python code [neither speeds up nor strengthens copying in prose]. <0.5>",
    "ma1": "[We can also look inside each model], using [the test from the induction head video]: [switch off the "
           "strongest copying heads], and see what breaks.",
    "ma2": "[In every one of the four runs], switching off just three heads [removes most of the copying], [between "
           "fifty seven and ninety one percent] [depending on the run and the kind of text]. [Switching off three random "
           "heads changes almost nothing].",
    "ma3": "So [a model that has never seen any code] [builds the same kind of copying circuit]. Interestingly, [where "
           "the circuit ends up], [in layer four or in layers six and seven], [depends on the random starting weights], "
           "[not on whether Python was in the training text].",
    "py1": "[So does Python make any difference at all]? <0.3> [Yes, for code itself].",
    "py2": "We asked each model to [finish a short Python function]. The model [trained without Python] simply [writes "
           "three backticks], the symbol that [ends a block of code in a web page], and stops.",
    "py3": "[The model trained with Python writes something that looks like code].",
    "py4": "[About a quarter of the Python group's answers] are [valid Python that a computer can read]. [For the group "
           "without Python, it is zero].",
    "py5": "But [valid is not the same as correct]. [This function, for example], [does not actually reverse anything]. "
           "[These are small models], and [their code is mostly nonsense in the right shape].",
    "hi1": "[There is one more small difference].",
    "hi2": "On [the test with repeated random tokens], [the Python group copies slightly better] [in both of its runs].",
    "hi3": "But [with only two runs per group], this is [a hint worth testing further], [not a result we can rely on].",
    "sp1": "[The biggest surprise] came from [comparing these runs with our earlier cloud run].",
    "sp2": "That run used [exactly the same model], and [exactly the same mix of text with twenty percent Python]. [Here "
           "it is in grey]. It [did not pass the copying threshold] until [about two hundred and twenty nine million "
           "tokens].",
    "sp3": "The new runs passed it [after about thirty six million tokens], [roughly six times sooner]. <0.4> What "
           "changed was [how the model was trained], along with [the order in which it saw the text]. How it was "
           "trained is [the subject of the video on DiLoCo].",
    "sm1": "[To sum up].",
    "sm2": "[We guessed that code], with all its repeated names, [teaches a model to copy]. We [tested it fairly], with "
           "and without Python, two runs each, and [wrote the rules down first].",
    "sm3": "[Both groups started copying at the same time], [just as strongly], [using the same kind of three-head "
           "circuit].",
    "sm4": "[Python does teach a model to write Python], at least a little.",
    "sm5": "But [the much bigger difference] came from [how the model was trained], not from what it read.",
}
