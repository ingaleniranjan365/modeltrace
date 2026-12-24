"""30-second vertical video: GPT-2 knew it was Moscow, then changed its mind. Frames drawn with cairo, piped to ffmpeg.
Usage: python3 kremlin.py frames <t...>   (writes still PNGs)   |   python3 kremlin.py video out.mp4"""
import math
import subprocess
import sys

import cairocffi as cairo

W, H, FPS = 1080, 1350, 30
MINT, INK, WHITE, HOT, DIM = (0.722, 0.961, 0.816), (0.04, 0.04, 0.04), (1, 1, 1), (1, 0.30, 0.43), (0.55, 0.55, 0.55)
BOLD, REG = ("Inter Display", cairo.FONT_WEIGHT_BOLD), ("Inter", cairo.FONT_WEIGHT_NORMAL)

# logit lens for "The Kremlin is in the city of" (GPT-2 small): layer, p(Moscow), p(Sochi), rank of Moscow, top word
L = [("0", 0, 0, 7920, ","), ("1", 0, 0, 6804, "the"), ("2", 0, 0, 5998, "the"), ("3", 0, 0, 5323, "the"),
     ("4", 0, 0, 5048, "the"), ("5", 0, 0, 4624, "the"), ("6", 0, 0, 3689, "the"), ("7", .0001, 0, 2051, "the"),
     ("8", .0001, .0001, 1099, "the"), ("9", .0013, .0014, 75, "the"), ("10", .266, .0815, 1, "Moscow"),
     ("11", .5363, .2245, 1, "Moscow"), ("out", .0274, .1759, 5, "Sochi")]
CARDS = [("Sydney Opera House", ["Sydney", "NSW", "Melbourne", "Canberra"], "Sydney"),
         ("Times Square", ["NYPD", "MTA", "Brooklyn", "Bronx"], None),
         ("Eiffel Tower", ["Amsterdam", "Barclays", "Canary", "Copenhagen"], None)]

# timeline (seconds)
T_HOOK, T_PROMPT, T_LAYERS = 0.0, 3.2, 5.6
STEP = 0.95                      # seconds per layer
T_FLIP = T_LAYERS + STEP * 12    # output layer appears
T_HEAD = T_FLIP + 2.6
T_END = T_HEAD + 7.0
DUR = T_END + 4.5


def ease(x):
    x = max(0.0, min(1.0, x))
    return 1 - (1 - x) ** 3


def text(c, s, x, y, size, font=BOLD, color=INK, align="left", alpha=1.0):
    c.select_font_face(font[0], cairo.FONT_SLANT_NORMAL, font[1])
    c.set_font_size(size)
    ext = c.text_extents(s)
    if align == "center":
        x -= ext[4] / 2
    elif align == "right":
        x -= ext[4]
    c.set_source_rgba(*color, alpha)
    c.move_to(x, y)
    c.show_text(s)
    return ext[4]


def rrect(c, x, y, w, h, r):
    r = min(r, h / 2, w / 2) if w > 0 else 0
    c.new_sub_path()
    c.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    c.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    c.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    c.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    c.close_path()


def sq(p):
    return min(1.0, math.sqrt(p) / math.sqrt(0.6))


def frame(t):
    s = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
    c = cairo.Context(s)
    if t < T_PROMPT:                                   # hook
        flip = t > 1.6
        c.set_source_rgb(*(INK if flip else MINT)); c.paint()
        a1 = ease(t / 0.35)
        text(c, "GPT-2 knew", 80, 560, 112, color=WHITE if flip else INK, alpha=a1)
        text(c, "the answer.", 80, 690, 112, color=WHITE if flip else INK, alpha=a1)
        if flip:
            a2 = ease((t - 1.6) / 0.25)
            text(c, "Then it changed", 80, 880, 92, color=HOT, alpha=a2)
            text(c, "its mind.", 80, 990, 92, color=HOT, alpha=a2)
    elif t < T_LAYERS:                                  # the prompt, typed
        c.set_source_rgb(*WHITE); c.paint()
        prompt = "The Kremlin is in the city of"
        n = int(len(prompt) * ease((t - T_PROMPT) / 1.4))
        text(c, "We asked GPT-2 small:", 80, 470, 44, REG, DIM)
        text(c, prompt[:n] + ("" if n < len(prompt) else ""), 80, 600, 70)
        if n == len(prompt) and int(t * 3) % 2 == 0:
            c.set_source_rgb(*INK); c.rectangle(80, 640, 160, 10); c.fill()
        text(c, "and read its answer after every one of its 12 layers.", 80, 760, 38, REG, DIM)
    elif t < T_HEAD:                                    # layers
        c.set_source_rgb(*WHITE); c.paint()
        k = min(len(L) - 1, int((t - T_LAYERS) / STEP))
        local = (t - T_LAYERS - k * STEP) / STEP
        flipped = k == len(L) - 1
        top = 70
        c.set_source_rgb(*(HOT if flipped and local < 0.25 else MINT))
        c.rectangle(0, 0, W, 360); c.fill()
        text(c, "Its final answer" if flipped else "Its answer at layer " + L[k][0], 80, top + 70, 38, REG, INK)
        word = L[k][4]
        size = 150 if len(word) < 7 else 140
        jolt = (math.sin(local * 40) * 14 * (1 - local)) if flipped and local < 0.5 else 0
        text(c, word, 80 + jolt, top + 230, size, color=WHITE if flipped and local < 0.25 else INK)
        rk = L[k][3]
        note = "Moscow is its first choice" if rk == 1 else f"Moscow is number {rk:,} on its list"
        text(c, note, 80, top + 280, 34, REG, INK)
        # stack of layers, newest at top
        y0, row = 420, 62
        for i in range(len(L) - 1, -1, -1):
            yy = y0 + (len(L) - 1 - i) * row
            name = "output" if L[i][0] == "out" else "layer " + L[i][0]
            on = i == k
            text(c, name, 80, yy + 34, 28, BOLD if on else REG, INK if on else DIM)
            c.set_source_rgb(0.93, 0.93, 0.93); rrect(c, 250, yy + 6, 600, 40, 10); c.fill()
            if i <= k:
                grow = ease(local / 0.6) if i == k else 1.0
                wm, ws = 600 * sq(L[i][1]) * grow, 600 * sq(L[i][2]) * grow
                c.set_source_rgb(*INK); rrect(c, 250, yy + 6, max(wm, 0.01), 20, 6); c.fill()
                c.set_source_rgb(*HOT); rrect(c, 250, yy + 26, max(ws, 0.01), 20, 6); c.fill()
                text(c, L[i][4], 870, yy + 36, 30, BOLD if on else REG, HOT if (i == len(L) - 1) else INK)
        text(c, "Moscow", 250, 1290, 32, BOLD, INK); text(c, "Sochi", 420, 1290, 32, BOLD, HOT)
        text(c, "bar: confidence at that layer", 560, 1290, 28, REG, DIM)
        if flipped and local > 0.45:
            a = ease((local - 0.45) / 0.3)
            c.set_source_rgba(*INK, 0.88 * a); c.rectangle(0, 360, W, 900); c.fill()
            text(c, "Layers 10 and 11 said Moscow.", 80, 640, 50, BOLD, WHITE, alpha=a)
            text(c, "Its last block pushed it to Sochi.", 80, 720, 50, BOLD, HOT, alpha=a)
    elif t < T_END:                                     # head 9.8
        c.set_source_rgb(*INK); c.paint()
        text(c, "Why do models do this?", 80, 170, 60, color=WHITE)
        text(c, "One clue: attention head 9.8 reads the landmark", 80, 240, 34, REG, (0.8, 0.8, 0.8))
        text(c, "and writes words that go with it.", 80, 285, 34, REG, (0.8, 0.8, 0.8))
        for j, (title, words, hit) in enumerate(CARDS):
            st = T_HEAD + 0.6 + j * 1.8
            if t < st:
                continue
            yy = 360 + j * 300
            a = ease((t - st) / 0.3)
            text(c, title, 80, yy + 50, 44, BOLD, WHITE, alpha=a)
            x = 80
            for m, w in enumerate(words):
                if t < st + 0.2 + m * 0.18:
                    break
                c.select_font_face(*BOLD); c.set_font_size(38)
                wd = c.text_extents(w)[4] + 44
                c.set_source_rgba(*(MINT if w == hit else (0.22, 0.22, 0.22)), a)
                rrect(c, x, yy + 85, wd, 70, 35); c.fill()
                text(c, w, x + 22, yy + 133, 38, BOLD, INK if w == hit else WHITE, alpha=a)
                x += wd + 14
            if title == "Eiffel Tower" and t > st + 1.2:
                text(c, "These point to London, not Paris.", 80, yy + 210, 34, REG, HOT)
    else:                                               # end card
        c.set_source_rgb(*MINT); c.paint()
        a = ease((t - T_END) / 0.4)
        text(c, "Observability,", 80, 520, 100, alpha=a)
        text(c, "one level down.", 80, 630, 100, alpha=a)
        text(c, "modeltrace: trace a model like a request,", 80, 760, 38, REG, alpha=a)
        text(c, "then prove it by switching parts off.", 80, 810, 38, REG, alpha=a)
        text(c, "github.com/ingaleniranjan365/modeltrace", 80, 1000, 40, BOLD, alpha=a)
        text(c, "GPT-2 small. Logit lens; numbers rounded.", 80, 1240, 28, REG, (0.25, 0.25, 0.25), alpha=a)
    return s


def rgb(s):
    # cairo RGB24 is BGRX in memory; convert to RGB for ffmpeg
    import numpy as np
    a = np.ndarray((H, s.get_stride() // 4, 4), np.uint8, s.get_data())[:, :W]
    return a[:, :, [2, 1, 0]].tobytes()


def audio(path):
    import wave
    import numpy as np
    sr = 44100
    n = int(DUR * sr)
    out = np.zeros(n)
    tt = np.arange(n) / sr

    def add(t0, sig):
        i = int(t0 * sr)
        j = min(n, i + len(sig))
        if i < n:
            out[i:j] += sig[: j - i]

    def note(f, d, vol, kind="sine"):
        x = np.arange(int(d * sr)) / sr
        env = np.exp(-x * (6 / d))
        w = np.sin(2 * np.pi * f * x) if kind == "sine" else (2 * ((f * x) % 1) - 1)
        return vol * env * w

    def kick(vol=0.5):
        x = np.arange(int(0.25 * sr)) / sr
        f = 120 * np.exp(-x * 18) + 45
        return vol * np.exp(-x * 14) * np.sin(2 * np.pi * np.cumsum(f) / sr)

    beat = 60 / 126
    t = 0.0
    while t < T_END + 3:                         # steady pulse
        if not (T_FLIP - 0.05 < t < T_FLIP + 0.9):
            add(t, kick(0.38 if t < T_LAYERS else 0.45))
        t += beat
    pad = 0.05 * (np.sin(2 * np.pi * 110 * tt) + 0.6 * np.sin(2 * np.pi * 164.8 * tt)) * np.clip(tt / 2, 0, 1)
    out += pad * np.clip((DUR - tt) / 2, 0, 1)
    add(1.6, note(98, 1.2, 0.35, "saw") + note(103.8, 1.2, 0.25, "saw"))     # hook turn
    for i in range(len(L) - 1):                     # one rising tone per layer
        f = 330 + math.sqrt(L[i][1]) * 900
        add(T_LAYERS + i * STEP, note(f, 0.5 if L[i][1] > 0.1 else 0.22, 0.28 if L[i][1] > 0.1 else 0.16))
    hit = note(220, 1.4, 0.45, "saw") + note(233, 1.4, 0.4, "saw") + note(311, 1.4, 0.3, "saw")
    noise = np.random.default_rng(0).normal(0, 0.25, len(hit)) * np.exp(-np.arange(len(hit)) / sr * 7)
    add(T_FLIP, hit + noise)
    for j, (_, words, _) in enumerate(CARDS):       # chips pop
        st = T_HEAD + 0.6 + j * 1.8
        for m in range(len(words)):
            add(st + 0.2 + m * 0.18, note(660 + 110 * m, 0.15, 0.12))
    add(T_END, note(440, 1.6, 0.25) + note(554.4, 1.6, 0.2) + note(659.3, 1.6, 0.18))
    out = out / max(1e-9, np.abs(out).max()) * 0.85
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr)
        wf.writeframes((out * 32767).astype(np.int16).tobytes())


if __name__ == "__main__":
    if sys.argv[1] == "frames":
        for ts in sys.argv[2:]:
            frame(float(ts)).write_to_png(f"/tmp/still_{ts}.png")
    else:
        dst = sys.argv[2]
        audio("/tmp/kremlin.wav")
        p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                              "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", "/tmp/kremlin.wav",
                              "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                              "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", dst + ".tmp.mp4"],
                             stdin=subprocess.PIPE)
        for f in range(int(DUR * FPS)):
            p.stdin.write(rgb(frame(f / FPS)))
        p.stdin.close()
        if p.wait() == 0:
            import os
            os.replace(dst + ".tmp.mp4", dst)
            print("ok", DUR)
