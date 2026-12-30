"""Narration for "Two ways to train: ordinary training vs DiLoCo" (site section 9), one line per beat.

Numbers: scripts/videos/data/extension.json (Track 2 DiLoCo run and runs/local-24m-py20-s42).
The loss landscape is a toy illustration and is labelled as one. See diloco_cheatsheet.md.
"""

VOICE = "af_heart"
THEME = "light"
CAPTIONS = True

SECTIONS = {
    "in1": "1 · Same model, different timing",
    "tr1": "2 · What training means",
    "or1": "3 · Ordinary training",
    "wy1": "4 · Why our cloud run was different",
    "hw1": "5 · How DiLoCo works",
    "ct1": "6 · Counting the steps",
    "cm1": "7 · How the two compared",
    "re1": "8 · A likely reason",
    "cv1": "9 · An honest caveat",
    "le1": "10 · The broader lesson",
    "sm1": "11 · Summary",
}

LINES = {
    "in1": "[In the video about Python code], [two sets of runs of the same model], on the same mix of text, [learned to "
           "copy at very different times].",
    "in2": "[The new runs] passed our copying threshold [after about thirty six million tokens]. [Our earlier cloud run] "
           "needed [about two hundred and twenty nine million].",
    "in3": "In this video, we look at [what was different]: [the way the model was trained]. <0.4>",
    "tr1": "[First, what does training actually mean]? <0.3>",
    "tr2": "A model is [a huge collection of numbers, called weights]. [Ours has twenty four million of them]. At the "
           "start, [they are random], so [the model's guesses are terrible].",
    "tr3": "We measure how bad the guesses are with [a single number, called the loss]. [Lower is better]. You can "
           "picture [all possible settings of the weights as a landscape], where [height is the loss], and [the goal is "
           "to get as low as possible].",
    "tr4": "Training repeats [one simple step]. [Show the model a batch of text], [work out which direction is downhill "
           "for every weight], and [take a small step that way].",
    "tr5": "Then [do it again, many thousands of times]. <0.3> [This picture is only an illustration]: [the real "
           "landscape has twenty four million directions, not two].",
    "or1": "[The simplest way to train is on a single machine].",
    "or2": "For our new runs, [one graphics card] processed [a batch of about sixteen thousand tokens] at each step.",
    "or3": "To get through [three hundred and sixty million tokens of text], it took [about twenty two thousand steps], "
           "[one after another].",
    "or4": "[Each step starts exactly where the previous one ended], so [every step builds on all the steps before it].",
    "wy1": "[Our earlier run was trained differently], because of [the computers we had].",
    "wy2": "We had [eight cheap cloud machines] with [ordinary processors], and [no graphics cards].",
    "wy3": "[The usual way to split training across machines] needs them to [share their results after every single "
           "step]. [Over slow network links], [the machines would spend most of their time waiting].",
    "wy4": "So we used [a method called DiLoCo], which stands for [distributed low communication training]. [It is "
           "designed for exactly this situation]: [share rarely], and [train separately in between]. <0.4>",
    "hw1": "[DiLoCo works in rounds].",
    "hw2": "[At the start of each round], [all eight workers receive a copy of the same shared model].",
    "hw3": "Each worker then [trains its own copy on its own share of the text], [taking fifty ordinary steps], "
           "[without talking to anyone].",
    "hw4": "Because [each worker sees different text], [the eight copies drift apart a little].",
    "hw5": "[At the end of the round], [each worker sends back how far its copy moved].",
    "hw6": "[A coordinator averages these eight moves into a single move], and [applies it to the shared model]. It also "
           "adds [a little momentum], which means it [keeps part of the direction from earlier rounds], [like a rolling "
           "ball].",
    "hw7": "Then [the next round starts from the new shared model], and [the whole process repeats].",
    "ct1": "[Let's count]. One round covers [eight workers], times [fifty steps], times [about sixteen thousand tokens], "
           "which is [about six and a half million tokens].",
    "ct2": "[Fifty five rounds] add up to [the same three hundred and sixty million tokens] [as ordinary training].",
    "ct3": "But [look at the number of steps]. Ordinary training took [about twenty two thousand steps in a row].",
    "ct4": "[Each DiLoCo worker] took only [two thousand seven hundred and fifty steps] over the whole run.",
    "ct5": "And [the shared model itself was updated just fifty five times]. <0.5>",
    "cm1": "[So how did the two methods compare]? On the left is [the loss on textbook-style text], [over the course of "
           "training].",
    "cm2": "[After about thirty million tokens], [ordinary training had already reached] [a loss of about three point nine], "
           "while [the DiLoCo run was still at about five point five].",
    "cm3": "[By the end], [ordinary training was at about three point zero], and [DiLoCo at about three point two five]. "
           "[Ordinary training was ahead the whole way].",
    "cm4": "On the right is [our copying score]. [Ordinary training starts copying almost straight away], while [the "
           "DiLoCo run only gets going] [after about one hundred and thirty million tokens]. <0.5>",
    "re1": "[Why would DiLoCo be so much slower here]? We have [a likely explanation], though [we have not tested it "
           "directly].",
    "re2": "[Learning builds step on step]. [Each step improves on where the previous one left off].",
    "re3": "When [eight workers each take fifty steps] and [their moves are averaged], the result behaves more like [one "
           "careful step in an averaged direction] than like [eight times as many steps].",
    "re4": "So the DiLoCo run had [far fewer steps in a row to build on]: [two thousand seven hundred and fifty per "
           "worker], against [twenty two thousand for ordinary training].",
    "cv1": "[But we have to be careful], because [three things differed between these runs], not just one.",
    "cv2": "[The first is the training method itself]: [DiLoCo with eight workers], against [ordinary training on one "
           "machine].",
    "cv3": "[The second is the step size]. [The DiLoCo run made its steps] [gradually smaller over training], while [the "
           "new runs kept the step size constant].",
    "cv4": "[The third is the text itself]. [Both used the same sources in the same mix], but [prepared separately], so "
           "[the model saw them in a different order].",
    "cv5": "So [we cannot yet say how much each of these mattered]. [Separating them would take more runs], [each changing "
           "just one thing at a time].",
    "le1": "[There is a broader lesson here], for [anyone who studies how abilities appear during training].",
    "le2": "It is tempting to say that [a model learns to copy after a certain amount of text].",
    "le3": "But [the same model, reading the same mix of text], started copying [after about thirty six million tokens in "
           "one setup], and [about two hundred and twenty nine million in another].",
    "le4": "So [when a skill appears depends on how the model is trained], [not only on the model and the data it reads].",
    "sm1": "[To sum up]. [Training means taking many small steps downhill on the loss].",
    "sm2": "[Ordinary training on one machine] took [about twenty two thousand steps in a row].",
    "sm3": "[DiLoCo lets slow-connected machines train together], by [training separately] and [averaging their moves "
           "every fifty steps].",
    "sm4": "[In our runs, ordinary training learned faster], and [started copying about six times sooner].",
    "sm5": "But [three things differed at once], so [the exact cause is still an open question].",
}
