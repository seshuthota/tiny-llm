"""Shared pieces for the explainer videos: narration, timing, captions, rendering.

A video is a list of Scenes. Each scene has narration (a list of sentences) and
a draw function. The narration is spoken with Kokoro (see tts_worker.py), and
the scene lasts as long as its speech plus short pauses, so editing the text
re-times the video. Frames are drawn with matplotlib and piped to ffmpeg.

Environment variables:
    TTS_PYTHON  python with `kokoro` installed (default ../duplex/.venv-tts/bin/python)
    TTS_VOICE   Kokoro voice (default af_heart)
    TTS_SPEED   speaking speed (default 0.9)
    VIDEO_FPS   frames per second (default 24)
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import textwrap
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
CACHE = REPO / "scripts/videos/.cache"
OUT_DIR = REPO / "docs/videos"
TTS_PYTHON = os.environ.get("TTS_PYTHON", str(REPO.parent / "duplex/.venv-tts/bin/python"))
VOICE = os.environ.get("TTS_VOICE", "af_heart")
SPEED = float(os.environ.get("TTS_SPEED", "0.9"))
FPS = int(os.environ.get("VIDEO_FPS", "24"))
W, H = 1280, 720
SR = 24000

# Site palette (docs/style.css, light theme)
C = {
    "bg": "#fbfaf7", "panel": "#ffffff", "ink": "#1d2330", "muted": "#5f6878",
    "line": "#e4e1d9", "accent": "#0f6e8c", "accent2": "#c2571a",
    "good": "#2f7d4f", "bad": "#b3342b", "code": "#f3f1ec",
}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "text.color": C["ink"], "axes.edgecolor": C["line"],
    "axes.labelcolor": C["muted"], "xtick.color": C["muted"], "ytick.color": C["muted"],
    "axes.facecolor": C["panel"], "figure.facecolor": C["bg"],
})

LEAD, GAP, TAIL = 0.6, 0.5, 1.2  # seconds: before first sentence, between sentences, after last


@dataclass
class Ctx:
    t: float                 # seconds since the scene started
    T: float                 # scene length
    starts: list[float]      # start time of each sentence within the scene
    ends: list[float]

    @property
    def k(self) -> int:
        """Index of the sentence being spoken (or last spoken)."""
        k = -1
        for i, s in enumerate(self.starts):
            if self.t >= s:
                k = i
        return k

    def since(self, k: int) -> float:
        """Seconds since sentence k started (negative before it starts)."""
        return self.t - self.starts[min(k, len(self.starts) - 1)]

    def prog(self, k: int, dur: float = 1.0) -> float:
        """0→1 ramp starting when sentence k starts, lasting `dur` seconds (eased)."""
        x = min(max(self.since(k) / max(dur, 1e-6), 0.0), 1.0)
        return x * x * (3 - 2 * x)

    def span(self, k0: int, k1: int) -> float:
        """0→1 linear ramp from the start of sentence k0 to the end of sentence k1."""
        a, b = self.starts[k0], self.ends[min(k1, len(self.ends) - 1)]
        return min(max((self.t - a) / max(b - a, 1e-6), 0.0), 1.0)


@dataclass
class Scene:
    title: str
    say: list[str]
    draw: Callable[[plt.Figure, Ctx], None]
    durations: list[float] = field(default_factory=list)


# ---------------------------------------------------------------- narration
def _wav_path(text: str) -> Path:
    h = hashlib.sha1(f"{VOICE}|{SPEED}|{text}".encode()).hexdigest()[:16]
    return CACHE / "tts" / f"{h}.wav"


def speak(sentences: list[str]) -> list[Path]:
    """Synthesize each sentence once (cached by text, voice and speed)."""
    (CACHE / "tts").mkdir(parents=True, exist_ok=True)
    todo = [{"text": s, "out": str(_wav_path(s))} for s in dict.fromkeys(sentences) if not _wav_path(s).exists()]
    if todo:
        job = CACHE / "tts_job.json"
        job.write_text(json.dumps({"voice": VOICE, "speed": SPEED, "items": todo}))
        print(f"[tts] speaking {len(todo)} sentences with {VOICE} at {SPEED}x")
        subprocess.run([TTS_PYTHON, str(REPO / "scripts/videos/tts_worker.py"), str(job)], check=True,
                       stdout=subprocess.DEVNULL)
    return [_wav_path(s) for s in sentences]


def read_wav(p: Path) -> np.ndarray:
    with wave.open(str(p)) as w:
        assert w.getframerate() == SR and w.getsampwidth() == 2
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768


# ---------------------------------------------------------------- drawing helpers
def header(fig: plt.Figure, series: str, title: str) -> None:
    fig.text(0.04, 0.945, series.upper(), fontsize=11, color=C["accent"], weight="bold")
    fig.text(0.04, 0.895, title, fontsize=22, weight="bold", color=C["ink"], va="center")


def caption(fig: plt.Figure, text: str, alpha: float = 1.0) -> None:
    if not text:
        return
    fig.patches.append(plt.Rectangle((0, 0), 1, 0.135, transform=fig.transFigure, color=C["ink"], alpha=0.92 * alpha, zorder=50))
    lines = textwrap.wrap(text, 92)[:3]
    fig.text(0.5, 0.068, "\n".join(lines), ha="center", va="center", fontsize=17 if len(lines) < 3 else 15,
             color="white", alpha=alpha, zorder=51, linespacing=1.35)


def token_row(ax, tokens: list[str], x0: float, y: float, w: float, h: float = 0.09, colors=None,
              fontsize: int = 15, alpha: float = 1.0, edge=None) -> list[tuple[float, float]]:
    """Draw tokens as boxes left to right. Returns each box's (x_center, width)."""
    out, x = [], x0
    for i, t in enumerate(tokens):
        label = t.replace(" ", "␣") if t.strip() == "" else t
        bw = max(0.035, 0.0105 * len(label) + 0.02) * w
        fc = (colors[i] if colors else C["code"])
        ax.add_patch(plt.Rectangle((x, y - h / 2), bw, h, facecolor=fc, edgecolor=(edge[i] if edge else C["line"]),
                                   lw=1.5, alpha=alpha, transform=ax.transAxes))
        ax.text(x + bw / 2, y, label, ha="center", va="center", fontsize=fontsize, family="DejaVu Sans Mono",
                alpha=alpha, transform=ax.transAxes)
        out.append((x + bw / 2, bw))
        x += bw + 0.006
    return out


def blank_ax(fig: plt.Figure, rect=(0.04, 0.16, 0.92, 0.68)):
    ax = fig.add_axes(rect)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return ax


def lerp(a: float, b: float, x: float) -> float:
    return a + (b - a) * x


# ---------------------------------------------------------------- build
def build(name: str, series: str, scenes: list[Scene], poster_at: float | None = None) -> Path:
    all_sents = [s for sc in scenes for s in sc.say]
    too_long = [s for s in all_sents if len(textwrap.wrap(s, 92)) > 3]
    if too_long:
        raise ValueError("captions longer than 3 lines; split these sentences:\n" + "\n".join(too_long))
    paths = speak(all_sents)
    audio_parts, timeline, vtt, t = [], [], [], 0.0
    i = 0
    for sc in scenes:
        start = t
        starts, ends = [], []
        audio_parts.append(np.zeros(int(LEAD * SR), np.float32))
        t += LEAD
        for j, s in enumerate(sc.say):
            a = read_wav(paths[i]); i += 1
            starts.append(t - start)
            vtt.append((t, t + len(a) / SR, s))
            audio_parts.append(a)
            t += len(a) / SR
            ends.append(t - start)
            if j < len(sc.say) - 1:
                audio_parts.append(np.zeros(int(GAP * SR), np.float32))
                t += GAP
        audio_parts.append(np.zeros(int(TAIL * SR), np.float32))
        t += TAIL
        timeline.append((start, t, sc, starts, ends))
    audio = np.concatenate(audio_parts)
    total = len(audio) / SR
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wav = CACHE / f"{name}.wav"
    with wave.open(str(wav), "w") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())

    # WebVTT captions
    def ts(x):
        return f"{int(x // 3600):02d}:{int(x % 3600 // 60):02d}:{x % 60:06.3f}"
    (OUT_DIR / f"{name}.vtt").write_text("WEBVTT\n\n" + "\n".join(f"{ts(a)} --> {ts(b)}\n{s}\n" for a, b, s in vtt))

    preview = os.environ.get("PREVIEW")
    if preview:  # render chosen frames (seconds, comma-separated, or "scenes") to PNGs and stop
        times = [(a + min(a + 0.6 + 2.5, b - 0.1)) / 2 + 1.5 for a, b, *_ in timeline] if preview == "scenes" else [float(x) for x in preview.split(",")]
        fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
        pdir = CACHE / "preview"; pdir.mkdir(exist_ok=True)
        for tt in times:
            start, end, sc, starts, ends = next(x for x in timeline if x[0] <= tt < x[1] or x is timeline[-1])
            ctx = Ctx(t=tt - start, T=end - start, starts=starts, ends=ends)
            fig.clf(); fig.patches.clear(); header(fig, series, sc.title); sc.draw(fig, ctx)
            k = ctx.k
            caption(fig, sc.say[k] if 0 <= k else "")
            fig.savefig(pdir / f"{name}_{tt:07.1f}.png")
        print("[preview]", pdir, [round(x, 1) for x in times], "scene starts:", [round(x[0], 1) for x in timeline])
        return pdir
    mp4 = OUT_DIR / f"{name}.mp4"
    ff = subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
        "-i", "-", "-i", str(wav), "-c:v", "libx264", "-preset", "medium", "-crf", "24", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "96k", "-shortest", "-movflags", "+faststart", str(mp4)], stdin=subprocess.PIPE)
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    n = int(total * FPS)
    poster_frame = int((poster_at if poster_at is not None else timeline[0][1] * 0.5) * FPS)
    print(f"[render] {name}: {total:.1f}s, {n} frames")
    for f in range(n):
        tt = f / FPS
        start, end, sc, starts, ends = next(x for x in timeline if x[0] <= tt < x[1] or x is timeline[-1])
        ctx = Ctx(t=tt - start, T=end - start, starts=starts, ends=ends)
        fig.clf()
        fig.patches.clear()
        header(fig, series, sc.title)
        sc.draw(fig, ctx)
        k = ctx.k
        cap = sc.say[k] if 0 <= k and ctx.t <= ends[k] + GAP * 0.9 else ""
        caption(fig, cap)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        ff.stdin.write(buf.tobytes())
        if f == poster_frame:
            plt.imsave(OUT_DIR / f"{name}.jpg", buf)
        if f % (FPS * 30) == 0:
            print(f"  {tt:6.1f}s / {total:.0f}s")
    ff.stdin.close()
    ff.wait()
    plt.close(fig)
    print(f"[done] {mp4} ({mp4.stat().st_size / 1e6:.1f} MB, {total / 60:.1f} min)")
    return mp4


def tag(ax, text: str = "illustration", x: float = 0.99, y: float = 0.99) -> None:
    """Small italic label, e.g. to mark a schematic picture that is not model data."""
    ax.text(x, y, text, ha="right", va="top", fontsize=11, color=C["muted"], style="italic", transform=ax.transAxes)


def arc(ax, x0, x1, y, rad=-0.45, color=None, lw=2.5, alpha=1.0, ls="-", y1=None) -> None:
    from matplotlib.patches import FancyArrowPatch
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y if y1 is None else y1), connectionstyle=f"arc3,rad={rad}",
                                 arrowstyle="-|>", mutation_scale=16, lw=lw, color=color or C["accent"],
                                 alpha=alpha, ls=ls, transform=ax.transAxes))


def pct(x: float) -> str:
    if x == 0:
        return "0%"
    return f"{100 * x:.0f}%" if x >= 0.01 else f"{100 * x:.2f}%"


def code_box(ax, text: str, x: float, y: float, w: float, h: float, title: str = "", color=None,
             fontsize: int = 12, alpha: float = 1.0, max_lines: int = 14) -> None:
    """A code panel: monospace text in a light box, clipped to max_lines."""
    ax.add_patch(plt.Rectangle((x, y - h), w, h, facecolor=C["code"], edgecolor=color or C["line"], lw=2,
                               alpha=alpha, transform=ax.transAxes))
    if title:
        ax.text(x, y + 0.02, title, fontsize=14, weight="bold", color=color or C["ink"], alpha=alpha,
                transform=ax.transAxes)
    lines = text.rstrip("\n").split("\n")[:max_lines]
    ax.text(x + 0.015, y - 0.02, "\n".join(l[:52] for l in lines), va="top", fontsize=fontsize,
            family="DejaVu Sans Mono", alpha=alpha, transform=ax.transAxes, linespacing=1.3)
