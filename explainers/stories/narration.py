"""Narration for "Still learning after the test goes flat" (site section 2), one line per beat.

Numbers: scripts/videos/data/story.json (baseline-9m-s42 checkpoints, 50 prompts, two judges) and REPORT.md §5
(name re-mention loss 3.72 -> 1.59; loss ranks the 7 final models like the judges). See stories_cheatsheet.md.
The example story opening was picked because the change is easy to see; the narration says so.
"""

VOICE = "af_heart"
THEME = "light"
CAPTIONS = True

SECTIONS = {
    "in1": "1 · Has it stopped learning?",
    "mo1": "2 · The model",
    "pz1": "3 · The puzzle",
    "jd1": "4 · Asking a judge",
    "s041": "5 · After 4 million tokens",
    "s121": "6 · After 12 million tokens",
    "s501": "7 · After 50 million tokens",
    "sa11": "8 · After 100 million tokens",
    "av1": "9 · Across all fifty openings",
    "wf1": "10 · Why the test went flat",
    "gp1": "11 · Where the gaps are",
    "ls1": "12 · The lesson",
    "sm1": "13 · Summary",
}

LINES = {
    "in1": "[When a model stops improving on our tests], [has it really stopped learning]?",
    "in2": "In this video, [we follow one small model through training], and [read the stories it writes at four "
           "different stages], [to find out]. <0.4>",

    "mo1": "[First, the model].",
    "mo2": "[It has nine million parameters], [which is tiny by modern standards].",
    "mo3": "[It was trained on a collection called TinyStories]: [simple children's stories], [written specially to help "
           "train very small models].",
    "mo4": "[During training], [we saved copies of the model at many stages], so that [we can go back and look at it at any "
           "point]. <0.4>",

    "pz1": "[To check what the model has learned], [we wrote a test of two hundred short questions], covering skills like "
           "[working out who she refers to], or [what happens after an event].",
    "pz2": "[On this test, accuracy rises quickly], and then [goes flat after about twelve million tokens of training]. "
           "[From there to the end, at one hundred million tokens], [it only creeps from eighty four to eighty six "
           "percent].",
    "pz3": "And yet [the loss], [the model's own measure of how well it predicts text], [keeps falling the whole time].",
    "pz4": "So [what is the model learning during that long flat stretch]? [Or has it really stopped]? <0.5>",

    "jd1": "To find out, [we asked the model to write stories], and [had them graded].",
    "jd2": "[We gave it the same fifty story openings] [at four stages of training].",
    "jd3": "[We mixed in stories from six other models], and [fifty real stories from TinyStories itself], [as a "
           "reference].",
    "jd4": "[Then we shuffled everything], and [hid which model wrote which story].",
    "jd5": "[An AI judge scored every story from one to five], [on grammar], [on coherence], meaning whether it makes "
           "sense, [on consistency], [meaning whether characters and facts stay the same], and [on creativity].",
    "jd6": "[Later, a second AI judge scored all of them again], [as a check]. <0.4>",

    "s041": "[Here is one story opening], [written by the model at each stage]. [We picked this one because the change is "
            "especially easy to see]. [It is one of the clearest examples], [not a typical one]. <0.4>",
    "s042": "The opening is: [there was a small dog who lived in a big house]. [Every morning, the dog]. [After four "
            "million tokens of training], [here is how the model continues].",
    "s043": "[It knows many words], [and some pieces of grammar]. But [the sentences do not make sense], and [characters "
            "like a caterpillar and a bear] [appear out of nowhere]. [The judge gives it one out of five on everything]. "
            "<0.4>",

    "s121": "[After twelve million tokens], [around where our test went flat].",
    "s122": "Now [the sentences are proper sentences], and there is [a dog], [a park], and [a new friend].",
    "s123": "But [the story is muddled]. [The dog plays with the dog], and [the dog gives the dog a new name]. [It is hard "
            "to tell who is who]. [The judge's average is two and a quarter]. <0.4>",

    "s501": "[After fifty million tokens].",
    "s502": "Now there is [a real story shape]: [an adventure], [a walk in the woods], and [dialogue].",
    "s503": "But [the characters still slip]. [The dog turns into a cat], and then [we get the cat and the cat]. [The "
            "judge's average is three]. <0.4>",

    "sa11": "[And after one hundred million tokens], [at the end of training].",
    "sa12": "Now [it is a coherent little story]. [The dog finds a broken door and is sad]. [A girl offers to help]. [They "
            "fix it together, with glue and a new knob], and [the dog thanks her].",
    "sa13": "There is [a problem], [a helper], and [a solution], and [the characters stay the same throughout]. [The "
            "judge's average is four and a quarter]. <0.5>",

    "av1": "[That was one example]. [Here are the averages over all fifty story openings].",
    "av2": "[The first judge's average rises] [from about one point one] [after four million tokens], [to two point one "
           "after twelve million], [to two point eight after fifty million], and [to three point zero at the end].",
    "av3": "[The second judge], [scoring the same stories without seeing the first judge's scores], [gives almost the "
           "same numbers].",
    "av4": "[For comparison], [real TinyStories stories score about four point four]. [So there is still a big gap]. <0.4>",
    "av5": "[Meanwhile, accuracy on our two hundred questions] [barely moved after twelve million tokens]. [The stories "
           "kept getting better] [long after the test went flat]. <0.5>",

    "wf1": "[Why did our test stop showing progress]?",
    "wf2": "[It checks a few specific skills], such as [working out who she refers to], or [what happens after an event].",
    "wf3": "[Once the model has learned those skills], [the test has nothing more to measure].",
    "wf4": "But [the model keeps getting better at things the test does not check]: [using rare words], [remembering "
           "characters], and [keeping a story on track].",
    "wf5": "For example, [when a character's name comes back later in a story], [the model's surprise at that name] "
           "[falls from three point seven two] [to one point five nine], [between twelve and one hundred million "
           "tokens]. <0.5>",

    "gp1": "[Where is the model still weak]?",
    "gp2": "[Here are the judge's scores for the model at the end of training], [on each of the four qualities].",
    "gp3": "[And here are the scores for real TinyStories stories].",
    "gp4": "[Grammar is the closest to real stories]. [Coherence and creativity get the lowest scores], and [consistency "
           "is also far behind]. [The model can write correct sentences] [more easily than a story that hangs together], "
           "[or one that surprises]. <0.5>",

    "ls1": "[So what is the lesson]?",
    "ls2": "[A flat score on a test] [does not mean the model has stopped learning]. [It may simply mean that the test has "
           "run out of things to measure].",
    "ls3": "[Narrow tests are useful for finding specific skills], but [to track overall progress], [it helps to measure "
           "broadly], for example [by reading and judging what the model actually writes].",
    "ls4": "And in our experiments, [the plain loss turned out to be a good guide]: [it ranked our seven final models] [in "
           "nearly the same order as the judges did]. <0.5>",

    "sm1": "[To sum up]. [Our diagnostic test stopped improving] [after about twelve million tokens].",
    "sm2": "But [the same story opening went from nonsense], [to a muddled story], [to a short, coherent story with a "
           "problem and a solution].",
    "sm3": "[Two AI judges agree] that [average quality rose from about one to about three out of five].",
    "sm4": "[The test had saturated], while [the model kept on learning things that the test does not measure].",
}
