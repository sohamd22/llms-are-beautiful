"""Compose a calm soundtrack for the animation from the same data, so the sound follows the picture.

Each piece gets:
  - a soft sustained chord, picked by hand for the mood like its color (CHORDS);
  - a few piano-like notes where the model fires hardest. A dot higher on the map plays a
    higher note, a dot further right sounds further right;
  - a small bell each time a pinned word appears.
Every chord is in C major, so any order of pieces sounds like one progression.

--style bloom is a second version with no piano: each note swells in softly and stays, so a
piece builds its own chord the way its dots build a stain.

Writes out/llms-are-beautiful.wav, one seamless loop to lay under the video:
  uv run --with numpy python scripts/sound.py --pieces grief,code,a-joke
  ffmpeg -i out/llms-are-beautiful.mp4 -i out/llms-are-beautiful.wav -c:v copy -c:a aac -b:a 192k out/with-sound.mp4
"""
import argparse
import base64
import json
import pathlib
import re
import wave

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = {"piano": ROOT / "out" / "llms-are-beautiful.wav", "bloom": ROOT / "out" / "llms-are-beautiful-bloom.wav"}
RATE = 48000

# Timing and the choice of pinned words, kept the same as in app.js.
LEAD_S, WRITE_S, PIECE_S = 0.15, 3.2, 4.2
MAX_PINS = 3
FILLER = set("given named now tell main word text another each because thing things made make experience".split())

# One chord per piece, root first.
CHORDS = {
    "grief": "A C E G B",           # A minor 9: sad, unresolved
    "code": "C E G D",              # C add 9: clean
    "embarrassment": "G C D F",     # G suspended: hanging, awkward
    "awe": "F A C E G",             # F major 9: wide open
    "envy": "E G B D",              # E minor 7: dark
    "a poem": "D F A C E",          # D minor 9: night
    "pride": "G B D E",             # G6: bright
    "a joke": "C E G A D",          # C 6/9: light
    "arithmetic": "F A C G",        # F add 9: steady
    "joy": "C E G B",               # C major 7
    "fear": "E G B D",              # E minor 7
    "anger": "D F A C",             # D minor 7
    "love": "F A C E G",            # F major 9
    "loneliness": "A C E G B",      # A minor 9
    "nostalgia": "C E G B",         # C major 7
    "disgust": "D F A C",           # D minor 7
    "guilt": "E G B D",             # E minor 7
}
DEFAULT_CHORD = "C E G D"
SEMITONE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

STEPS = 16                                      # notes fall on a grid of 16 steps per piece
NOTES_PER_PIECE = {"piano": 8, "bloom": 6}
PAD, NOTE, BLOOM, BELL = 0.16, 0.5, 0.15, 0.2   # how loud each layer is
REVERB = {"piano": 0.5, "bloom": 0.7}           # how much of the sound comes back from the "room"


# ---------- the data ----------

def load():
    lines = (ROOT / "data" / "runs.js").read_text().splitlines()
    runs = json.loads(lines[0].removeprefix("window.RUNS = ").removesuffix(";"))
    feats = json.loads(lines[1].removeprefix("window.FEATS = ").removesuffix(";"))
    sky = json.loads((ROOT / "data" / "sky.js").read_text().strip().removeprefix("window.SKY = ").removesuffix(";"))
    xy = np.frombuffer(base64.b64decode(sky["xy"]), dtype="<i2").reshape(-1, 2) / 32767
    return runs, {int(i): f for i, f in feats.items()}, xy


def strength(act, highest):
    return min(1.15, max(0, act) / max(highest, 0.5)) ** 0.7


def stem(w):
    return w[: max(4, len(w) - 3)] if len(w) > 4 else w


def agreed_word(feat):
    described = re.findall("[a-z]+", (feat["l"] or "").lower())
    for w in feat["w"]:
        for d in described:
            longer = len(w) <= 5 and len(d) > len(w) and d.startswith(w)
            same = d == w or (len(w) >= 4 and d.startswith(stem(w)) and len(d) >= len(w) - 1)
            if not same and not longer:
                continue
            word = d if longer and d not in (w + "s", w + "es") else w
            if word not in FILLER:
                return word
    return None


def pins(words, feats):
    """[(feature, word index)] for the pinned words: which dot, and when its word appears."""
    total = {}
    for word in words:
        for i, v in word:
            total[i] = total.get(i, 0) + v
    chosen = []
    for i, v in sorted(total.items(), key=lambda kv: -kv[1]):
        if len(chosen) == MAX_PINS or (chosen and v < chosen[0][2] * 0.25):
            break
        text = agreed_word(feats[i])
        if not text or any(stem(t) == stem(text) or t.startswith(text) or text.startswith(t) for _, _, _, t in chosen):
            continue
        fired, at = 0, 0
        for at, word in enumerate(words):
            fired += sum(u for j, u in word if j == i)
            if fired >= v / 3:
                break
        chosen.append((i, at, v, text))
    return [(i, at) for i, at, _, _ in chosen]


# ---------- the instruments ----------

def hz(midi):
    return 440 * 2 ** ((midi - 69) / 12)


def chord_notes(chord, low, high):
    """The chord's notes between two MIDI numbers, lowest first."""
    classes = {SEMITONE[n] for n in chord.split()}
    return [m for m in range(low, high + 1) if m % 12 in classes]


def seconds(duration):
    return np.arange(int(duration * RATE)) / RATE


def swell(t, attack, release_at, release):
    """Rise smoothly over `attack` seconds, hold, then fall smoothly from `release_at`."""
    up = 0.5 - 0.5 * np.cos(np.pi * np.clip(t / attack, 0, 1))
    down = 0.5 + 0.5 * np.cos(np.pi * np.clip((t - release_at) / release, 0, 1))
    return up * down


def held(freq, phase, attack=1.6, hold=PIECE_S + 0.9):
    """A soft tone that swells in, holds and fades, slightly different in each ear so it sounds wide."""
    t = seconds(hold + 3.3)
    shape = swell(t, attack, hold, 3.2) * (1 + 0.12 * np.sin(2 * np.pi * 0.11 * t + phase))
    ears = []
    for detune in (0.9985, 1.0015):
        f = freq * detune
        ears.append(shape * (np.sin(2 * np.pi * f * t + phase)
                             + 0.22 * np.sin(2 * np.pi * 2 * f * t)
                             + 0.06 * np.sin(2 * np.pi * 3 * f * t)))
    left, right = ears
    # each ear also gets some of the other, so it still sounds full on a phone's single speaker
    return np.stack([left + 0.4 * right, right + 0.4 * left], axis=1) * (220 / freq) ** 0.35


def piano(freq):
    """A felt-piano note: a soft start, and higher overtones that die away first."""
    decay = 1.7 * (330 / freq) ** 0.5
    t = seconds(min(7, decay * 5))
    note = sum(level * np.exp(-t * fade / decay) * np.sin(2 * np.pi * freq * k * t)
               for k, level, fade in ((1, 1, 1), (2, 0.32, 1.9), (3, 0.1, 3.2), (4, 0.035, 4.5)))
    return note * np.clip(t / 0.018, 0, 1) ** 2 * (330 / freq) ** 0.25


def bell(freq):
    """A small glass bell: a pure tone with one faint overtone that is slightly out of tune."""
    t = seconds(5)
    note = np.exp(-t / 1.1) * np.sin(2 * np.pi * freq * t) + 0.12 * np.exp(-t / 0.35) * np.sin(2 * np.pi * freq * 2.76 * t)
    return note * np.clip(t / 0.006, 0, 1)


def room(length=4.5, rng=np.random.default_rng(7)):
    """The echo of a large soft room: fading noise with the brightness taken off."""
    t = seconds(length)
    noise = rng.standard_normal((len(t), 2)) * np.exp(-t / 0.75)[:, None]
    spectrum = np.fft.rfft(noise, axis=0)
    freqs = np.fft.rfftfreq(len(t), 1 / RATE)
    spectrum *= (1 / (1 + (freqs / 2800) ** 2) * (freqs > 120))[:, None]
    echo = np.fft.irfft(spectrum, n=len(t), axis=0)
    return echo / np.sqrt((echo ** 2).sum(axis=0))


def convolve(sound, echo):
    n = len(sound) + len(echo) - 1
    size = 1 << (n - 1).bit_length()
    return np.fft.irfft(np.fft.rfft(sound, size, axis=0) * np.fft.rfft(echo, size, axis=0), size, axis=0)[:n]


# ---------- the score ----------

def score(run, feats, xy, style):
    """What to play for one piece: (seconds after the piece begins, instrument, MIDI note, loudness, left-right)."""
    chord = CHORDS.get(run["id"], DEFAULT_CHORD)
    words = [[(i, strength(a, feats[i]["m"])) for i, a in t["a"] if i < len(xy)] for t in run["tokens"]]
    word_s = WRITE_S / len(words)

    def note_for(feature, low, high, taken=(), apart=1):
        """The chord note for a dot: the higher the dot, the higher the note. It keeps at
        least `apart` semitones from every note in `taken`."""
        choices = chord_notes(chord, low, high)
        height = np.clip(0.5 + xy[feature][1] / 1.6, 0, 1)
        target = round(height * (len(choices) - 1))
        free = [n for n, c in enumerate(choices) if all(abs(c - t) >= apart for t in taken)] or range(len(choices))
        return choices[min(free, key=lambda n: (abs(n - target), -n))]

    root = SEMITONE[chord.split()[0]]
    if style == "piano":
        events = [(-0.5, "pad", m, 1, 0) for m in chord_notes(chord, 52, 67)]
        events.append((-0.5, "pad", 36 + root, 1.5, 0))            # the root, low
        events.append((LEAD_S, "piano", 48 + root, 0.55, 0))       # and once more as the piece begins
    else:   # only the root and its fifth underneath: the notes themselves build the chord
        events = [(-0.5, "pad", 36 + root, 0.8, 0), (-0.5, "pad", 43 + root, 0.45, 0)]

    # the strongest firing in each step of the grid; the busiest steps get a note
    step_s = WRITE_S / STEPS
    best = {}
    for k, word in enumerate(words):
        if word:
            feature, v = max(word, key=lambda iv: iv[1])
            step = min(STEPS - 1, int(k * word_s / step_s))
            if v > best.get(step, (0, 0))[1]:
                best[step] = (feature, v)
    loudest = max(v for _, v in best.values())
    played = []
    for step in sorted(sorted(best, key=lambda s: -best[s][1])[:NOTES_PER_PIECE[style]]):
        feature, v = best[step]
        if style == "piano":     # struck notes: never the same one twice running
            note = note_for(feature, 57, 79, played[-1:])
        else:                    # held notes sound together, so no two may sit a semitone apart
            note = note_for(feature, 57, 79, played, apart=2)
        played.append(note)
        events.append((LEAD_S + step * step_s, style, note, 0.45 + 0.55 * v / loudest, xy[feature][0]))

    for feature, at in pins(words, feats):
        events.append((LEAD_S + at * word_s + 0.05, "bell", note_for(feature, 79, 93), 1, xy[feature][0]))
    return events


def render(runs, feats, xy, style):
    loop = len(runs) * PIECE_S
    # Three passes are laid down and the middle one is kept, so the end of the loop runs into its start.
    mix = np.zeros((int((3 * loop + 12) * RATE), 2))
    rng = np.random.default_rng(3)
    for n, run in enumerate(runs):
        for at, instrument, midi, loudness, side in score(run, feats, xy, style):
            if instrument == "pad":
                sound = held(hz(midi), rng.uniform(0, 6.28)) * PAD * loudness
            elif instrument == "bloom":     # swells in as its dot glows and stays until the piece is finished
                sound = held(hz(midi), rng.uniform(0, 6.28), attack=0.45, hold=PIECE_S + 0.2 - at) * BLOOM * loudness
                sound = sound * np.array([1 - 0.3 * side, 1 + 0.3 * side])
            else:
                mono = (piano(hz(midi)) * NOTE if instrument == "piano" else bell(hz(midi)) * BELL) * loudness
                angle = (np.clip(side * 0.7, -1, 1) + 1) * np.pi / 4
                sound = mono[:, None] * np.array([np.cos(angle), np.sin(angle)])
            for lap in (0, 1, 2):
                start = max(0, int((lap * loop + n * PIECE_S + at) * RATE))
                mix[start : start + len(sound)] += sound
    mix = mix + REVERB[style] * convolve(mix, room())[: len(mix)]
    mix = mix[int(loop * RATE) : int(2 * loop * RATE)]
    mix *= 10 ** (-21 / 20) / np.sqrt((mix ** 2).mean())           # a quiet, even level
    return np.tanh(mix / 0.9) * 0.9                                # and no peak can clip


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pieces", help="only these pieces, in this order, e.g. grief,code,a-joke")
    parser.add_argument("--style", choices=["piano", "bloom"], default="piano")
    args = parser.parse_args()
    runs, feats, xy = load()
    if args.pieces:
        by_id = {r["id"]: r for r in runs}
        runs = [by_id[p.replace("-", " ")] for p in args.pieces.split(",")]
    sound = render(runs, feats, xy, args.style)
    out = OUT[args.style]
    out.parent.mkdir(exist_ok=True)
    with wave.open(str(out), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes((sound * 32767).astype("<i2").tobytes())
    print(f"wrote {out} ({len(sound) / RATE:.1f} s)")


if __name__ == "__main__":
    main()
