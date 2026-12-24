"""Hero image for the GPT-2 forward-pass post: every layer and every head of GPT-2 small, drawn from real activations.

usage: python3 experiments/render_every_layer.py walkthrough.json out_dir  (walkthrough.json from experiments/export_walkthrough_ioi.py)
Writes hero.png (2400x1260), and hero.gif + hero.mp4 (a light sweeping through the 12 layers).
"""
import base64, json, math, subprocess, sys
import numpy as np, cairocffi as cairo, cv2

W, H = 2400, 1260
BG = (10, 14, 19)
TEAL = np.array([45, 212, 191]); CORAL = np.array([249, 115, 102]); AMBER = np.array([251, 191, 36])
FONT = "DM Sans"


def arr(p):
    return np.frombuffer(base64.b64decode(p["f16"]), dtype=np.float16).astype(np.float32).reshape(p["shape"])


def seq_map(x):  # 0..1 -> bg..teal..white
    x = np.clip(x, 0, 1)[..., None]
    bg = np.array(BG, float)
    lo = bg + (TEAL - bg) * np.clip(x * 1.6, 0, 1)
    return np.where(x < 0.62, lo, TEAL + (255 - TEAL) * np.clip((x - 0.62) / 0.38, 0, 1) * 0.85).astype(np.uint8)


def div_map(x):  # -1..1 -> coral..bg..teal
    x = np.clip(x, -1, 1)[..., None]; bg = np.array(BG, float)
    return np.where(x >= 0, bg + (TEAL - bg) * x ** 0.7, bg + (CORAL - bg) * (-x) ** 0.7).astype(np.uint8)


def amb_map(x):  # 0..1 -> bg..amber..white
    x = np.clip(x, 0, 1)[..., None]; bg = np.array(BG, float)
    return np.where(x < 0.7, bg + (AMBER - bg) * (x / 0.7) ** 0.8, AMBER + (255 - AMBER) * (x - 0.7) / 0.3 * 0.7).astype(np.uint8)


def pool_cols(a, n):
    T, D = a.shape; k = D // n
    return a[:, : k * n].reshape(T, n, k).mean(2)


def surface_from(rgb):
    h, w, _ = rgb.shape
    buf = np.zeros((h, w, 4), np.uint8); buf[..., 0] = rgb[..., 2]; buf[..., 1] = rgb[..., 1]; buf[..., 2] = rgb[..., 0]; buf[..., 3] = 255
    return cairo.ImageSurface.create_for_data(memoryview(buf).cast("B"), cairo.FORMAT_RGB24, w, h, w * 4), buf


def blit(ctx, rgb, x, y, w, h, smooth=False):
    s, _buf = surface_from(rgb)
    ctx.save(); ctx.translate(x, y); ctx.scale(w / rgb.shape[1], h / rgb.shape[0])
    ctx.set_source_surface(s, 0, 0); ctx.get_source().set_filter(cairo.FILTER_GOOD if smooth else cairo.FILTER_NEAREST)
    ctx.paint(); ctx.restore()


def text(ctx, s, x, y, size, rgb=(220, 226, 230), weight=cairo.FONT_WEIGHT_NORMAL, anchor="l", alpha=1.0):
    ctx.select_font_face(FONT, cairo.FONT_SLANT_NORMAL, weight); ctx.set_font_size(size)
    w = ctx.text_extents(s)[4]
    dx = {"l": 0, "c": -w / 2, "r": -w}[anchor]
    ctx.set_source_rgba(rgb[0] / 255, rgb[1] / 255, rgb[2] / 255, alpha); ctx.move_to(x + dx, y); ctx.show_text(s)


def rrect(ctx, x, y, w, h, r):
    ctx.new_sub_path(); ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0); ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi); ctx.arc(x + r, y + r, r, math.pi, 1.5 * math.pi); ctx.close_path()


def render(d):
    T = len(d["tokens"]); toks = [t["str"].replace("<|endoftext|>", "[start]") for t in d["tokens"]]
    surf = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H); ctx = cairo.Context(surf)
    ctx.set_source_rgb(*[c / 255 for c in BG]); ctx.paint()
    # header
    text(ctx, "GPT-2 small, one forward pass", 60, 78, 40, (240, 244, 246), cairo.FONT_WEIGHT_BOLD)
    text(ctx, "every layer, every attention head, real activations", 60, 116, 24, (150, 165, 172))
    text(ctx, "12 layers  ×  12 attention heads  ×  3,072 MLP neurons per layer   ·   124,439,808 weights", W - 60, 78, 22, (150, 165, 172), anchor="r")
    text(ctx, "prompt: “" + d["prompt"] + "”", W - 60, 116, 22, (200, 210, 214), anchor="r")
    # geometry
    LX0, LX1 = 390, 2030; n = 12; colw = (LX1 - LX0) / n; cw = colw - 14
    yA, tile = 190, (cw - 2 * 5) / 3; yA1 = yA + 4 * tile + 3 * 5
    yM0, yM1 = yA1 + 60, yA1 + 60 + 300
    yR0, yR1 = yM1 + 70, H - 90
    rowh = (yR1 - yR0) / T
    # token chips (aligned with residual rows)
    for i, t in enumerate(toks):
        cy = yR0 + (i + 0.5) * rowh
        text(ctx, t.strip() or "·", 236, cy + 7, min(20, rowh * 0.8), (225, 232, 235), anchor="r")
    # embedding column
    emb = arr(d["embed"]) + arr(d["pos_embed"])
    e = pool_cols(emb, 24); e = e / (np.percentile(np.abs(e), 99) + 1e-6)
    blit(ctx, div_map(e), 260, yR0, 90, yR1 - yR0)
    text(ctx, "embed", 305, yR0 - 16, 18, (150, 165, 172), anchor="c")
    # stream lines through everything at each token row
    ctx.set_line_width(1)
    for i in range(T):
        cy = yR0 + (i + 0.5) * rowh
        ctx.set_source_rgba(45 / 255, 212 / 255, 191 / 255, 0.10); ctx.move_to(350, cy); ctx.line_to(LX1 + 20, cy); ctx.stroke()
    cols = []
    for L in range(n):
        lay = d["layers"][L]; x = LX0 + L * colw + 7
        cols.append((x, cw))
        ctx.set_source_rgba(1, 1, 1, 0.035); rrect(ctx, x - 5, yA - 50, cw + 10, H - 70 - (yA - 50), 10); ctx.fill()
        text(ctx, f"Layer {L + 1}", x + cw / 2, yA - 18, 21, (235, 240, 242), cairo.FONT_WEIGHT_BOLD, "c")
        pat = arr(lay["pattern"])
        for h in range(12):
            r, c = divmod(h, 3); tx = x + c * (tile + 5); ty = yA + r * (tile + 5)
            p = np.nan_to_num(pat[h]); p = p / (p.max() + 1e-6)
            blit(ctx, seq_map(p ** 0.6), tx, ty, tile, tile)
        text(ctx, "12 heads", x + cw / 2, yA1 + 26, 16, (140, 155, 162), anchor="c")
        mlp = np.maximum(arr(lay["mlp_post"]), 0); m = pool_cols(mlp ** 1.0, 48)
        m = m / (np.percentile(m, 99) + 1e-6)
        blit(ctx, amb_map(m), x, yM0, cw, yM1 - yM0)
        res = arr(lay["resid_post"]); rr = pool_cols(res, 48)
        rr = rr / (np.percentile(np.abs(rr), 98, axis=1, keepdims=True) + 1e-6)  # each token's row on its own scale (the start token's is huge)
        blit(ctx, div_map(rr), x, yR0, cw, yR1 - yR0)
    text(ctx, "attention: who each token looks at", LX0 - 20, yA + 2 * tile, 17, (140, 155, 162), anchor="r")
    text(ctx, "MLP neurons", LX0 - 20, (yM0 + yM1) / 2, 17, (140, 155, 162), anchor="r")
    text(ctx, "(each token, its own)", LX0 - 20, (yM0 + yM1) / 2 + 22, 15, (110, 125, 132), anchor="r")
    text(ctx, "residual stream →", LX0 + 4, yR1 + 34, 17, (140, 155, 162))
    # output
    ox = LX1 + 40
    text(ctx, "next token", ox, yA - 18, 21, (235, 240, 242), cairo.FONT_WEIGHT_BOLD)
    top = d["top"][:6]; mx = top[0][1]
    for i, (tok, p) in enumerate(top):
        y = yA + 10 + i * 64
        text(ctx, tok.strip(), ox, y + 22, 24, (240, 244, 246) if i == 0 else (180, 192, 198), cairo.FONT_WEIGHT_BOLD if i == 0 else cairo.FONT_WEIGHT_NORMAL)
        bw = 210 * p / mx
        ctx.set_source_rgba(*(TEAL / 255), 1 if i == 0 else 0.45); rrect(ctx, ox, y + 32, max(bw, 4), 12, 4); ctx.fill()
        text(ctx, f"{p * 100:.0f}%", ox + max(bw, 4) + 10, y + 44, 18, (180, 192, 198))
    text(ctx, "top 6 of 50,257 tokens", ox, yA + 6 * 64 + 22, 16, (120, 135, 142))
    ly = yR0 + (T - 0.5) * rowh
    ctx.set_source_rgba(45 / 255, 212 / 255, 191 / 255, 0.8); ctx.set_line_width(2.5)
    ctx.move_to(LX1 + 4, ly); ctx.line_to(ox + 40, ly); ctx.line_to(ox + 40, yA + 6 * 64 + 40); ctx.stroke()
    ctx.move_to(ox + 32, yA + 6 * 64 + 52); ctx.line_to(ox + 40, yA + 6 * 64 + 40); ctx.line_to(ox + 48, yA + 6 * 64 + 52); ctx.stroke()
    text(ctx, "last token's vector", ox + 52, ly - 10, 16, (140, 155, 162))
    buf = np.frombuffer(surf.get_data(), np.uint8).reshape(H, W, 4)[..., :3][..., ::-1].copy()
    return buf, cols, (yA - 50, H - 70)


def animate(img, cols, yr, out):
    small = cv2.resize(img, (1200, 630), interpolation=cv2.INTER_AREA)
    dim = (small.astype(np.float32) * 0.32 + np.array(BG, np.float32) * 0.68).astype(np.uint8)
    sx = 1200 / W; frames = []
    nF = 72
    xs = [(c[0] * sx, (c[0] + c[1]) * sx) for c in cols]
    for f in range(nF):
        t = f / (nF - 1)
        prog = min(1, t / 0.8) * 13  # columns lit so far (12 layers + output)
        lit = dim.copy()
        lit[:, : int(390 * sx)] = small[:, : int(390 * sx)]
        for i, (a, b) in enumerate(xs):
            k = np.clip(prog - i, 0, 1)
            if k > 0:
                a_, b_ = int(a) - 3, int(b) + 3
                lit[:, a_:b_] = (dim[:, a_:b_] * (1 - k) + small[:, a_:b_] * k).astype(np.uint8)
        k = np.clip(prog - 12, 0, 1)
        o = int(2030 * sx)
        lit[:, o:] = (dim[:, o:] * (1 - k) + small[:, o:] * k).astype(np.uint8)
        lit[: int(140 * sx)] = small[: int(140 * sx)]
        frames.append(lit)
    frames += [small] * 24
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1200x630", "-r", "24", "-i", "-",
                          "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", f"{out}/hero.mp4"], stdin=subprocess.PIPE)
    for fr in frames: p.stdin.write(fr.tobytes())
    p.stdin.close(); p.wait()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", f"{out}/hero.mp4", "-vf",
                    "fps=12,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=4", f"{out}/hero.gif"], check=True)


if __name__ == "__main__":
    d = json.load(open(sys.argv[1])); out = sys.argv[2]
    img, cols, yr = render(d)
    cv2.imwrite(f"{out}/hero.png", img[..., ::-1])
    animate(img, cols, yr, out)
    print("ok")
