"""Narration for "Activation patching: finding where the answer travels" (site section 4), one line per beat.

Numbers: scripts/videos/data/patching.json (baseline-9m-s42, 165 aligned pairs). See patching_cheatsheet.md.
"""

VOICE = "af_heart"
THEME = "light"
CAPTIONS = True

SECTIONS = {
    "in1": "1 · Activation patching",
    "qu1": "2 · The question",
    "tw1": "3 · Two runs: clean and corrupted",
    "gr1": "4 · Inside the model: a grid of states",
    "ex1": "5 · The patching experiment",
    "pr1": "6 · Where the pronoun information travels",
    "co1": "7 · A harder question: colours",
    "la1": "8 · The colour arrives too late",
    "hd1": "9 · Finding the head that moves it",
    "mi1": "10 · Our mistake",
    "ru1": "11 · Rules we now follow",
    "sm1": "12 · Summary",
}

LINES = {
    "in1": "[When a language model gives the right answer], [how do we find out which parts inside it did the work]?",
    "in2": "[One of the most useful tools for this] [is called activation patching]. In this video, [we explain how it "
           "works], [show what it revealed in our small story models], and [describe a mistake we made with it, and how "
           "we fixed it]. <0.4>",

    "qu1": "[Let's start with an example].",
    "qu2": "[Our small model, trained on children's stories], reads: [one day, Mia was very happy, so]. [It then predicts "
           "the next word, she], [with ninety seven percent probability].",
    "qu3": "To do that, [the model has to carry a piece of information], [that Mia is a girl], [from the word Mia] [all "
           "the way to the blank at the end].",
    "qu4": "But [where does that information travel]? [Through which layer], [which part], [at which position]? <0.4>",

    "tw1": "[Activation patching starts with two versions of the same prompt].",
    "tw2": "[In the second version, we swap just one word]: [Mia becomes Sam]. [Now the model predicts he], [with ninety "
           "six percent probability].",
    "tw3": "[Everything else in the two prompts is identical], so [the only difference is the information carried by that "
           "one word].",
    "tw4": "[We measure how much the model prefers she over he], using [a score called the logit difference]. [It is "
           "strongly positive for the Mia version], and [strongly negative for the Sam version]. <0.4>",

    "gr1": "[Now picture the inside of the model as a grid].",
    "gr2": "[Each column is one position in the prompt], and [each row is one layer of the model]. [Our model has eight "
           "layers].",
    "gr3": "[Each box is the model's internal state] [at that position after that layer]: [a list of numbers], [a bit like "
           "running notes that the model keeps as it reads].",
    "gr4": "[The box at the top right], [at the last position after the last layer], [is turned into the model's answer]. "
           "<0.4>",

    "ex1": "[Here is the experiment]. [We run the model on the corrupted prompt], [the one with Sam].",
    "ex2": "But [at one chosen box], [we replace the model's internal state] [with the state from the same box in the clean "
           "run], [the one with Mia].",
    "ex3": "[Then we let the model carry on], and [see whether its answer switches back from he towards she].",
    "ex4": "[If it switches back completely], [we call that one hundred percent restoration]: [that box was carrying the "
           "information we care about]. [If nothing changes, the restoration is zero]. <0.4>",

    "pr1": "[We did this at every layer], [for the box at the word Mia and the box at the final position], and "
           "[averaged over many pairs of prompts like this one].",
    "pr2": "[Patching the box at the word Mia] [restores the answer fully in the first layers], [which makes sense], "
           "because [that is where the name is]. [In later layers it restores less and less], [because by then the "
           "information has already moved on].",
    "pr3": "[The interesting question is the final position], [where the answer is produced]. [Here the information arrives "
           "gradually].",
    "pr4": "[After layer one, almost nothing is restored]. [After layer three, about a third]. [After layer six, about "
           "seventy percent], and [after layer seven, about ninety percent]. [So the pronoun information is moved to the "
           "answer step by step], [through the middle layers]. <0.5>",

    "co1": "[Now a harder kind of question].",
    "co2": "[Mia has a red ball]. [She puts the ball in a box]. [Later, she opens the box and sees the]. [The answer should "
           "be red]. [In the corrupted version, the ball is blue].",
    "co3": "[Here is something telling]. [For this pair, the model prefers red in both versions]. [When the ball is blue, "
           "its preference for red shrinks], but [it never actually switches to blue].",
    "co4": "[Across fifty colour questions like this], [our model leans towards the mentioned colour every single time], "
           "but [changes its answer in only one of them]. <0.4>",

    "la1": "[Patching shows why].",
    "la2": "[For colours], [almost nothing reaches the final position] [through the first six layers]: [at most about twenty "
           "percent].",
    "la3": "[Then, after layer seven], [it jumps to over eighty percent].",
    "la4": "[The colour information arrives right at the end], [with almost no layers left to use it]. [That helps explain "
           "why the model leans the right way] [but rarely changes its answer]. <0.5>",

    "hd1": "[We can zoom in further], and [patch one attention head at a time].",
    "hd2": "[This grid shows the restoration from each of the sixty four heads], [at the final position], [for the colour "
           "questions].",
    "hd3": "[A single head restores sixty four percent on its own]. [It sits in the seventh layer], [which is labelled layer "
           "six here], [because the labels count from zero]. [One head does most of the work of carrying the colour].",
    "hd4": "[When we trained the same kind of model again] [from different random starting weights], [a different single "
           "head did this job], but [always in the same late layers]. <0.5>",

    "mi1": "[Now for a mistake we made].",
    "mi2": "[In our first analysis], [we patched every position at once], and found that [the very first layer of the model] "
           "[restored about eighty nine percent of the answer]. [It looked like the key circuit].",
    "mi3": "But [patching every position at once] [also copies in the swapped word itself]. [Of course the answer comes back]: "
           "[we had simply put Mia back into the prompt]. <0.4>",
    "mi4": "[When we patched only at the swapped word], [the first layer restored ninety four percent].",
    "mi5": "But [when we patched only at the final position], [it restored just eleven percent].",
    "mi6": "So [the first layer does not do any reasoning]. [It mostly just passes each word along to the rest of the "
           "model]. <0.5>",

    "ru1": "[That mistake taught us some rules].",
    "ru2": "[First, patch at specific positions], [either the swapped word or the final position], and [never everywhere at "
           "once].",
    "ru3": "[Second, only compare prompts with the same number of tokens], [so that positions line up]. [Some of our "
           "original pairs had different lengths], [which quietly misaligned the comparison].",
    "ru4": "And [third, show that a part matters by restoring it], [not just by looking at what it does]. <0.5>",

    "sm1": "[To sum up]. [Activation patching runs a corrupted prompt], [copies in one internal state from the clean run], "
           "and [checks whether the right answer comes back].",
    "sm2": "[In our story model, pronoun information moves to the answer gradually], [through the middle layers].",
    "sm3": "[Colour information arrives only in the last layer or two], [carried by a single head], [which helps explain why "
           "the model is weak at colour questions].",
    "sm4": "And [patching everything at once misled us], so [we now patch specific positions], [on carefully matched pairs].",
}
