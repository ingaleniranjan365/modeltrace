"""Cover for part 2: one real backward pass through GPT-2 small (data from export_backward_ioi.py).
usage: python3 experiments/render_backward_cover.py backward-ioi.json out_dir   -> hero.png (2400x1260), hero.gif, hero.mp4 (slopes sweeping back)"""
import json, math, subprocess, sys
import numpy as np, cairocffi as cairo, cv2
W, H = 2400, 1260
BG = (10, 14, 19); CORAL = np.array([249, 115, 102]); AMBER = np.array([251, 191, 36]); TEAL = np.array([45, 212, 191])
FONT = "DM Sans"
def cmap(x, col):
    x = np.clip(x, 0, 1)[..., None]; bg = np.array(BG, float)
    return np.where(x < 0.7, bg + (col - bg) * (x / 0.7) ** 0.9, col + (255 - col) * (x - 0.7) / 0.3 * 0.75).astype(np.uint8)
def surface_from(rgb):
    h, w, _ = rgb.shape; buf = np.zeros((h, w, 4), np.uint8); buf[..., 0] = rgb[..., 2]; buf[..., 1] = rgb[..., 1]; buf[..., 2] = rgb[..., 0]; buf[..., 3] = 255
    return cairo.ImageSurface.create_for_data(memoryview(buf).cast("B"), cairo.FORMAT_RGB24, w, h, w * 4), buf
def blit(ctx, rgb, x, y, w, h):
    s, _b = surface_from(rgb); ctx.save(); ctx.translate(x, y); ctx.scale(w / rgb.shape[1], h / rgb.shape[0])
    ctx.set_source_surface(s, 0, 0); ctx.get_source().set_filter(cairo.FILTER_NEAREST); ctx.paint(); ctx.restore()
def text(ctx, s, x, y, size, rgb=(220, 226, 230), bold=False, anchor="l"):
    ctx.select_font_face(FONT, 0, 1 if bold else 0); ctx.set_font_size(size); w = ctx.text_extents(s)[4]
    ctx.set_source_rgb(*[c / 255 for c in rgb]); ctx.move_to(x + {"l": 0, "c": -w / 2, "r": -w}[anchor], y); ctx.show_text(s)
def rrect(ctx, x, y, w, h, r):
    ctx.new_path(); ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0); ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi); ctx.arc(x + r, y + r, r, math.pi, 1.5 * math.pi); ctx.close_path()
def norm(a, q=99, p=0.5):
    a = np.asarray(a, float); return (a / (np.percentile(a, q) + 1e-12)) ** p
def render(d):
    toks = [t.replace("<|endoftext|>", "[start]") for t in d["tokens"]]; T = len(toks)
    surf = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H); ctx = cairo.Context(surf)
    ctx.set_source_rgb(*[c / 255 for c in BG]); ctx.paint()
    text(ctx, "GPT-2 small, one backward pass", 60, 78, 40, (240, 244, 246), True)
    text(ctx, "the slope for every weight, from one real training step", 60, 116, 24, (150, 165, 172))
    text(ctx, "slopes flow from the loss (right) back to layer 1 (left)   ·   124,439,808 weights, one slope each", W - 60, 78, 22, (150, 165, 172), anchor="r")
    text(ctx, "text: “" + d["prompt"] + "”", W - 60, 116, 22, (200, 210, 214), anchor="r")
    LX0, LX1 = 390, 2030; n = 12; colw = (LX1 - LX0) / n; cw = colw - 14
    yA, tile = 190, (cw - 2 * 5) / 3; yA1 = yA + 4 * tile + 3 * 5
    yM0, yM1 = yA1 + 60, yA1 + 60 + 300
    yR0, yR1 = yM1 + 70, H - 90; rowh = (yR1 - yR0) / T
    heads = np.array([l["head"] for l in d["layers"]]); hn = norm(heads, 99, 0.5)
    neur = np.array([l["neuron"] for l in d["layers"]]); nn_ = norm(neur, 99.5, 0.5)
    res = np.array([l["resid"] for l in d["layers"]] + [d["resid_final"]])  # (13, T)
    res = res[:, 1:] if False else res
    rn = norm(np.log1p(res / (np.median(res) + 1e-12)), 99, 1.0)
    for i, t in enumerate(toks):
        cy = yR0 + (i + 0.5) * rowh; text(ctx, t.strip() or "·", 236, cy + 7, min(20, rowh * 0.8), (225, 232, 235), anchor="r")
    cols = []
    for L in range(n):
        x = LX0 + L * colw + 7; cols.append((x, cw))
        ctx.set_source_rgba(1, 1, 1, 0.035); rrect(ctx, x - 5, yA - 50, cw + 10, H - 70 - (yA - 50), 10); ctx.fill()
        text(ctx, f"Layer {L + 1}", x + cw / 2, yA - 18, 21, (235, 240, 242), True, "c")
        for h in range(12):
            r, c = divmod(h, 3); tx = x + c * (tile + 5); ty = yA + r * (tile + 5)
            blit(ctx, cmap(np.full((1, 1), hn[L, h]), CORAL), tx, ty, tile, tile)
        text(ctx, "12 heads", x + cw / 2, yA1 + 26, 16, (140, 155, 162), anchor="c")
        g = nn_[L].reshape(64, 48)  # 3,072 neurons as a 64 x 48 grid
        blit(ctx, cmap(g, AMBER), x, yM0, cw, yM1 - yM0)
        blit(ctx, cmap(rn[L][:, None], CORAL), x, yR0, cw, yR1 - yR0)
    text(ctx, "attention heads:", LX0 - 20, yA + 2 * tile - 12, 17, (140, 155, 162), anchor="r")
    text(ctx, "size of each head's slopes", LX0 - 20, yA + 2 * tile + 12, 15, (110, 125, 132), anchor="r")
    text(ctx, "MLP: 3,072 neurons,", LX0 - 20, (yM0 + yM1) / 2 - 10, 17, (140, 155, 162), anchor="r")
    text(ctx, "size of each one's slopes", LX0 - 20, (yM0 + yM1) / 2 + 14, 15, (110, 125, 132), anchor="r")
    text(ctx, "← slope passed back to each token's vector", LX0 + 4, yR1 + 34, 17, (140, 155, 162))
    ox = LX1 + 40
    text(ctx, "loss", ox, yA - 18, 21, (235, 240, 242), True)
    ctx.set_source_rgba(*(CORAL / 255), 0.18); rrect(ctx, ox, yA, 300, 150, 18); ctx.fill_preserve()
    ctx.set_source_rgba(*(CORAL / 255), 1); ctx.set_line_width(3); ctx.stroke()
    text(ctx, f"{d['loss']:.2f}", ox + 150, yA + 90, 64, (245, 248, 250), True, "c")
    text(ctx, "average over every position", ox + 150, yA + 128, 16, (200, 180, 175), anchor="c")
    pl = d["p_target"]
    text(ctx, "right next token, % given:", ox, yA + 200, 18, (150, 165, 172))
    show = list(range(len(pl)))[-6:]
    for j, i in enumerate(show):
        y = yA + 236 + j * 46; tgt = d["targets"][i].strip()
        text(ctx, tgt, ox, y + 18, 22, (235, 240, 242), j == len(show) - 1)
        bw = 170 * pl[i]
        ctx.set_source_rgba(*(TEAL / 255), 0.9); rrect(ctx, ox + 100, y + 4, max(bw, 4), 14, 4); ctx.fill()
        text(ctx, f"{pl[i] * 100:.0f}%", ox + 108 + max(bw, 4), y + 18, 17, (180, 192, 198))
    ctx.set_source_rgba(*(CORAL / 255), 0.85); ctx.set_line_width(3)
    ay = yA + 75; ctx.move_to(ox - 6, ay); ctx.line_to(LX1 + 6, ay); ctx.stroke()
    ctx.move_to(LX1 + 18, ay - 9); ctx.line_to(LX1 + 6, ay); ctx.line_to(LX1 + 18, ay + 9); ctx.stroke()
    text(ctx, "brighter = bigger slope", 60, H - 40, 18, (140, 155, 162))
    text(ctx, "the last token has nothing after it to predict, so no slope reaches it", LX1, yR1 + 34, 17, (110, 125, 132), anchor="r")
    buf = np.frombuffer(surf.get_data(), np.uint8).reshape(H, W, 4)[..., :3][..., ::-1].copy()
    return buf, cols
def animate(img, cols, out):
    small = cv2.resize(img, (1200, 630), interpolation=cv2.INTER_AREA)
    dim = (small.astype(np.float32) * 0.30 + np.array(BG, np.float32) * 0.70).astype(np.uint8)
    sx = 1200 / W; frames = []; nF = 72
    xs = [(c[0] * sx, (c[0] + c[1]) * sx) for c in cols]; o = int(2030 * sx)
    for f in range(nF):
        prog = min(1, (f / (nF - 1)) / 0.8) * 13  # loss first, then layer 12 down to layer 1
        lit = dim.copy(); lit[:, : int(390 * sx)] = small[:, : int(390 * sx)]
        k = np.clip(prog, 0, 1); lit[:, o:] = (dim[:, o:] * (1 - k) + small[:, o:] * k).astype(np.uint8)
        for i, (a, b) in enumerate(reversed(xs)):
            k = np.clip(prog - 1 - i, 0, 1)
            if k > 0:
                a_, b_ = int(a) - 3, int(b) + 3; lit[:, a_:b_] = (dim[:, a_:b_] * (1 - k) + small[:, a_:b_] * k).astype(np.uint8)
        lit[: int(140 * sx)] = small[: int(140 * sx)]; lit[-int(60 * sx):] = small[-int(60 * sx):]
        frames.append(lit)
    frames += [small] * 24
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1200x630", "-r", "24", "-i", "-",
                          "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", f"{out}/hero.tmp.mp4"], stdin=subprocess.PIPE)
    for fr in frames: p.stdin.write(fr.tobytes())
    p.stdin.close(); p.wait(); subprocess.run(["mv", f"{out}/hero.tmp.mp4", f"{out}/hero.mp4"], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", f"{out}/hero.mp4", "-vf",
                    "fps=12,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=4", f"{out}/hero.tmp.gif"], check=True)
    subprocess.run(["mv", f"{out}/hero.tmp.gif", f"{out}/hero.gif"], check=True)
if __name__ == "__main__":
    d = json.load(open(sys.argv[1])); out = sys.argv[2]
    img, cols = render(d); cv2.imwrite(f"{out}/hero.png", img[..., ::-1]); animate(img, cols, out); print("ok", round(d["loss"], 3))
