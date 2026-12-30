"""Narration for "Grokking: from memorising to understanding" (site section 7), one line per beat.

Numbers: scripts/videos/data/grok.json (results of the modular-addition run, p = 97). See grokking_cheatsheet.md.
"""

VOICE = "af_heart"
THEME = "light"
CAPTIONS = True

SECTIONS = {
    "in1": "1 · Grokking",
    "st1": "2 · Memorising versus understanding",
    "ck1": "3 · The task: clock arithmetic",
    "qs1": "4 · Practice questions and new questions",
    "mm1": "5 · First, it memorises",
    "gk1": "6 · Then, suddenly, it understands",
    "ci1": "7 · Looking inside: numbers on a circle",
    "wh1": "8 · Why a circle helps",
    "fq1": "9 · Clock speeds",
    "ab1": "10 · Proof: remove the circles",
    "sd1": "11 · Why so sudden?",
    "sm1": "12 · Summary",
}

LINES = {
    "in1": "[Sometimes a model] that seems to have [only memorised its training examples] [suddenly starts to understand "
           "the rule behind them].",
    "in2": "[Researchers call this grokking]. In this video, [we watch it happen in a tiny model that we trained], and "
           "[we look inside to see what changed]. <0.4>",

    "st1": "[Imagine two students] [preparing for a maths test].",
    "st2": "[The first student, student A], [memorises the answers to every practice question].",
    "st3": "[Student B learns the method] for solving them.",
    "st4": "[On the practice questions], [both get everything right]. [You cannot tell them apart]. <0.4>",
    "st5": "But [on new questions], [student A fails], while [student B still gets them right]. [New questions are the "
           "real test of understanding].",

    "ck1": "[Our model's task] is a kind of arithmetic [that you already know from clocks].",
    "ck2": "[If it is nine o'clock] and [you add five hours], [you do not get fourteen o'clock]. [You go round the clock "
           "face], and [land on two o'clock].",
    "ck3": "[When you pass twelve], [you wrap around and start again].",
    "ck4": "[Our task works the same way], but [with ninety seven positions instead of twelve]. For example, [forty five "
           "plus seventy one] [is one hundred and sixteen].",
    "ck5": "[That is past ninety seven], so we wrap around: [one hundred and sixteen minus ninety seven] [is nineteen].",
    "ck6": "[The model is shown forty five plus seventy one], and [has to answer nineteen]. <0.4>",

    "qs1": "[How many questions are there]?",
    "qs2": "[Each of the two numbers] [can be anything from zero to ninety six], so there are [ninety seven times ninety "
           "seven], which is [nine thousand four hundred and nine possible questions].",
    "qs3": "[We show the model only thirty five percent of them] [during training]. [The other sixty five percent are kept "
           "hidden], and [used as new questions to test it].",
    "qs4": "[The model is tiny]: [just two layers]. [Each number is stored inside it] [as a list of one hundred and twenty "
           "eight values], [which the model learns]. <0.4>",

    "mm1": "[Here is what happens during training]. [The gold line is accuracy on the practice questions], and [the blue "
           "line is accuracy on the new questions].",
    "mm2": "[Very quickly], [by step two hundred], [the model gets every practice question right].",
    "mm3": "But [on new questions], [it gets only about a quarter right]. [Like student A], [it has memorised the practice "
           "set without learning the rule].",
    "mm4": "[If we stopped training here], [we would conclude that the model cannot learn clock arithmetic]. <0.5>",

    "gk1": "[But we kept training].",
    "gk2": "[There is a brief wobble around step six hundred]. [Then something remarkable happens].",
    "gk3": "[Between step six hundred and step one thousand], [accuracy on new questions shoots up] [to almost one hundred "
           "percent].",
    "gk4": "[By step one thousand four hundred], [the model answers every one of the new questions correctly].",
    "gk5": "[Without seeing a single extra example], [it now answers questions it has never seen]. <0.3> [This sudden "
           "jump is what we call grokking]. <0.5>",

    "ci1": "[So what changed inside the model]?",
    "ci2": "[Remember that each number is stored] [as a list of one hundred and twenty eight values].",
    "ci3": "[We can look for patterns] in [how the ninety seven numbers are arranged relative to each other].",
    "ci4": "[Here are all ninety seven numbers], [at each saved stage of training], [viewed from one particular angle] that "
           "we will explain in a moment. [At the start, they are a random cloud].",
    "ci5": "[By step one thousand], [exactly when accuracy jumps], [the numbers have arranged themselves into a circle].",
    "ci6": "[And the circle stays for the rest of training]. [The model has built itself a clock face]. <0.4>",
    "ci7": "[The accuracy chart shows two brief dips later on], [around steps three thousand four hundred] and [six thousand "
           "four hundred].",
    "ci8": "[Accuracy on the practice questions dips at the same moments], so [these are short bursts of unstable "
           "training]. [The model recovers within a few hundred steps].",

    "wh1": "[Why would a circle help with clock arithmetic]?",
    "wh2": "[Look at the numbers zero, one, two and three]. [Each step of plus one] [moves the same distance around the "
           "circle]. <0.3> [In this view], [every plus one is a turn of eleven steps], [out of ninety seven steps in a full circle].",
    "wh3": "That means [adding two numbers is the same as adding two turns]: [turn by the first number], [then turn by the "
           "second].",
    "wh4": "And [going past ninety seven] [simply means going round the circle again]. [The wrap-around comes for free]. <0.5>",

    "fq1": "In fact, [the model does not use just one circle]. [It uses several], [each turning at a different speed].",
    "fq2": "[A speed of one] [means going round once over all ninety seven numbers]. [A speed of eleven means going round "
           "eleven times]. [We call these speeds frequencies].",
    "fq3": "[Here is how much of the numbers' storage is taken up by each frequency], [over training]. [At the start, it is "
           "spread evenly], [with no pattern].",
    "fq4": "[As training goes on], [five frequencies take over]: [eleven], [eighteen], [nineteen], [twenty two], and "
           "[thirty six].",
    "fq5": "[Together, these five frequencies] go from [about twelve percent of the storage at the start], to [about sixty "
           "percent by the end]. <0.4>",

    "ab1": "[Is the model really using these circles]? [We can test it directly], [by editing the stored numbers].",
    "ab2": "[With everything intact], [the model answers all of the new questions correctly].",
    "ab3": "[If we remove just the five main frequencies] [from how the numbers are stored], [accuracy collapses to under "
           "two percent], [which is about the same as guessing].",
    "ab4": "[If instead we remove five random frequencies], [nothing changes at all].",
    "ab5": "And [if we remove everything except eight key frequencies], [out of forty eight], [the model still gets almost "
           "every new question right]. <0.3> [Those few circles are the solution]. <0.5>",

    "sd1": "[Why does the understanding appear so suddenly], [after memorising first]?",
    "sd2": "[We do not fully know], but [our data gives a clue].",
    "sd3": "[The dashed green line] shows [how much of the storage the five main frequencies take up].",
    "sd4": "[It was already growing during the memorisation phase], [from about twenty one percent at step two hundred] [to "
           "about thirty one percent at step eight hundred], [before accuracy on new questions jumped].",
    "sd5": "[During training] [we also applied a strong pull] [towards keeping the model's values small], [called weight "
           "decay]. [Researchers think this pull gradually favours] [the compact, general rule] [over a bulky memorised "
           "list], [until the rule takes over]. <0.5>",

    "sm1": "[To sum up]. [We trained a tiny model on clock arithmetic] [with ninety seven positions], [showing it only "
           "thirty five percent of the questions].",
    "sm2": "[By step two hundred, it had memorised them], but [it failed on new questions].",
    "sm3": "Then, [between steps six hundred and one thousand], [it suddenly started getting new questions right]. [That is "
           "grokking].",
    "sm4": "[Inside, the numbers arranged themselves on circles], so that [adding numbers became turning around a clock "
           "face].",
    "sm5": "And [removing just five of forty eight frequencies breaks it], while [keeping only eight is enough to make it "
           "work].",
}
