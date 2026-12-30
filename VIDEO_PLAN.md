# Explainer videos for the site — plan

## Goals

- **Audience:** curious people with no machine-learning background.
- **Pace:** explain every idea from the ground up, one at a time, before building on it. Prefer a longer video that is easy to follow over a short one that rushes. Each video is roughly 3–6 minutes.
- **Honesty:** every number on screen comes from a result file or checkpoint in this repo, the same rule `REPORT.md` follows. Where a picture is a simplified illustration rather than real data, the video says so.

## How they are made

- **Narration:** Kokoro-82M text-to-speech, run locally. Nothing is sent to an outside service.
  - It uses the existing environment `../duplex/.venv-tts` read-only; nothing extra is installed in this repo.
  - The default voice is `af_heart` at speed 0.9, so the pace is unhurried.
- **Pictures:** matplotlib, drawn frame by frame from the real data, styled to match the site's colours and fonts.
- **Timing follows the voice:** each scene lasts as long as its narration plus a short pause. Changing the wording re-times the video automatically.
- **Captions:** the narration is shown on screen sentence by sentence, and also saved as a WebVTT subtitle file.
- **Encoding:** ffmpeg writes `docs/videos/<name>.mp4` (H.264 + AAC, 720p) and a poster image. The target is under about 10 MB per video.
- **Code layout:** shared pieces go in `scripts/videos/common.py` (speech, captions, frame rendering, encoding). Each video has its own script, `scripts/videos/<name>.py`, which holds the narration text and the drawing code together, so a rerun rebuilds the video.
- **On the site:** a `<video controls preload="none">` with captions, placed in its section. The existing static figure stays as a fallback.

## The videos, in order of work

1. **"What is an induction head?"** (site §6), the pilot.
   1. A language model guesses the next word.
   2. Text is cut into tokens.
   3. Attention means each position can look back at earlier ones, and each "head" learns its own way of looking.
   4. The repetition trick: if "A B" came before and "A" appears again, guess "B".
   5. Why we test it with random gibberish: meaning can't help, so only copying works.
   6. The real attention pattern of head L4H2 in our 24M model, and what the diagonal stripe means.
   7. The same head replayed across training snapshots from 0 to 360M tokens.
   8. Proof that it matters: switching off 3 heads removes most of the copying, while 3 random heads do nothing.
2. **"Does code teach a model to copy?"** (site §11).
   1. The question and why it was a reasonable guess.
   2. What an experiment with two groups and a control means.
   3. Writing down pass/fail rules in advance.
   4. The four runs drawn out together, all crossing the line at about 36M tokens.
   5. The same 3-head circuit appears in every run.
   6. What Python *does* change.
   7. The surprise: the training method made a 6× difference.
3. **"Two ways to train: ordinary training vs DiLoCo"** (site §9). What an optimiser step is, why DiLoCo exists (many slow-connected machines), what workers and averaging are, and what we found it cost here.
4. **"Watching grokking happen"** (site §7). Memorising vs understanding. Modular arithmetic as clock arithmetic. Train vs validation accuracy. The sudden jump. The Fourier "clock" representation that appears, and how removing it breaks the model.
5. **"Activation patching: how we find which part does what"** (site §4). Two prompts that differ in one word. Swapping one internal piece from one run into the other. Reading off which piece carries the information. The mistake we made (patching every position) and why it misled us.
6. **"Same prompt, from 4M to 100M tokens"** (site §2). The same story prompt written at 4M, 12M, 50M and 100M tokens (one prompt picked for clarity, and the video says so), then the 50-prompt averages from both judges. Loss and judge scores rise alongside. Why our tests stopped improving while the stories kept getting better.
7. *(optional)* **"State tracking: a long plateau, then sudden learning"** (site §8).

## Process

1. Build the pilot (video 1) with the shared pieces, and review it on the tunnel link before going further.
2. Adjust the voice, pace, style and length from that feedback, then make videos 2–6.
3. Add the videos to `docs/index.html` and a note under "Reproduce it", then push to GitHub Pages.

## Status (2026-12-30)

Videos 1–6 were first made with matplotlib (`scripts/videos/<name>.py`), then remade with the
[explainer-video](https://github.com/manoletre/explainer-video) skill (Remotion, light theme). The Remotion
versions are the ones on the site (`docs/videos/`, 720p web copies); video 7 is not made.

| video | folder | length |
|---|---|---|
| 1 · induction head | `explainers/induction-head/` | 7.6 min |
| 2 · Python and copying | `explainers/python-copying/` | 6.8 min |
| 3 · DiLoCo | `explainers/diloco/` | 6.6 min |
| 4 · grokking | `explainers/grokking/` | 7.1 min |
| 5 · activation patching | `explainers/patching/` | 6.6 min |
| 6 · stories | `explainers/stories/` | 6.5 min |

Each folder has `narration.py` (script; brackets mark animation spans), `remotion/src/Video.tsx` (scenes),
`remotion/src/data.json` (a copy of the matching `scripts/videos/data/*.json`) and `<name>_cheatsheet.md`.
Shared helpers: `explainers/_shared/common.tsx`. Audio, node_modules and full-size MP4s are not committed.

To rebuild one: `~/.cache/explainer-video/venv/bin/python <skill>/scripts/make_narration.py explainers/<name>/narration.py`
(voice; call the venv python directly), then `python3 <skill>/scripts/remotion.py check explainers/<name>` and
`... render explainers/<name>`. Voice: `af_heart`; change `VOICE` in a `narration.py` and re-run to re-voice.

Corrections made while remaking: the patching video no longer says patching at the name restores the answer
"at every layer" (it falls from 1.0 to 0.01 by layer 7), and the stories video no longer says coherence and
creativity have the biggest gaps (consistency is as far behind as coherence).
