"""
Visuals for LinkedIn posts.

  card  -> a diagram drawn with Pillow, no extra API. The layout is chosen to fit the post:
             flow    = numbered step-by-step process with arrows
             compare = two-column comparison (mistake vs fix, before vs after)
             list    = headline + 3 key points
  photo -> stock photo from Pexels (free key) with a dark overlay and the headline on top.
           Falls back to the card if the photo can't be fetched.

The text for the image is derived from the finished post by Groq, so the picture
always matches the post and adds no new facts.
"""

import io
import json
import os
import random
import re

import requests
from PIL import Image, ImageDraw, ImageFont

SIZE = 1080  # square works best in the LinkedIn feed
NAVY = (11, 19, 43)
NAVY_LIGHT = (28, 37, 65)
WHITE = (255, 255, 255)
MUTED = (170, 182, 210)

FONT_DIRS = [
    "/usr/share/fonts/truetype/dejavu/",
    "/usr/share/fonts/dejavu/",
    "/Library/Fonts/",
    "C:/Windows/Fonts/",
]
BOLD_NAMES = ["DejaVuSans-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf"]
REG_NAMES = ["DejaVuSans.ttf", "Arial.ttf", "arial.ttf"]


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    for d in FONT_DIRS:
        for n in (BOLD_NAMES if bold else REG_NAMES):
            path = os.path.join(d, n)
            if os.path.exists(path):
                return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


def _hex(color: str, default=(255, 183, 3)):
    m = re.fullmatch(r"#?([0-9a-fA-F]{6})", (color or "").strip())
    if not m:
        return default
    v = m.group(1)
    return tuple(int(v[i:i + 2], 16) for i in (0, 2, 4))


def _clean(s: str) -> str:
    """Keep Latin text/punctuation; drop emoji (the card font can't draw them)."""
    s = re.sub(r"[^\x20-\x7E\u00A0-\u024F\u2010-\u2027\u2190-\u21FF]", "", s or "")
    return re.sub(r"\s+", " ", s).strip()


def _wrap(draw, text, font, max_w):
    lines, cur = [], ""
    for word in text.split():
        trial = (cur + " " + word).strip()
        if draw.textlength(trial, font=font) <= max_w:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


# ---------------------------------------------------------------- spec ----
def make_spec(chat_fn, post: str, topic: str, layout: str = "auto") -> dict:
    """Ask Groq for the image content. chat_fn(messages, max_tokens) -> str."""
    prompt = (
        "From the LinkedIn post below, create the content for a diagram image.\n"
        "Return ONLY a JSON object with these keys:\n"
        '  "layout": "flow" if the post describes steps, a process or a framework in order; '
        '"compare" if it contrasts two things (mistake vs fix, before vs after, myth vs reality); '
        'otherwise "list"\n'
        '  "label": 1-2 word category in capitals (e.g. "AI WORKFLOW")\n'
        '  "title": punchy headline, max 8 words\n'
        '  "points": for "list": exactly 3 takeaways (max 9 words each); '
        'for "flow": 3 or 4 steps in order (max 6 words each); for "compare": []\n'
        '  "left": for "compare" only: {"title": max 3 words, "points": 3 items, max 6 words each}\n'
        '  "right": for "compare" only: same shape as "left" (the better side)\n'
        '  "photo_query": 2-3 plain English words describing a fitting stock photo '
        "(objects or scenes, no people names)\n"
        '  "alt": one sentence describing the image for screen readers\n'
        "Rules: use only ideas already in the post, add no new facts or numbers, "
        "no emoji, no hashtags.\n\n"
        f"POST:\n{post}"
    )
    spec = {}
    try:
        raw = chat_fn([{"role": "user", "content": prompt}], 3000)
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        spec = json.loads(m.group(0)) if m else {}
    except Exception as e:
        print(f"Visual spec fallback ({e})")

    lines = [l.strip(" •-–\u2022") for l in post.splitlines()
             if l.strip() and not l.strip().startswith("#")]
    title = _clean(spec.get("title")) or _clean(lines[0])[:70] or _clean(topic)[:70]
    points = [_clean(p) for p in (spec.get("points") or []) if _clean(p)]

    def side(d):
        d = d if isinstance(d, dict) else {}
        return {"title": _clean(d.get("title")),
                "points": [_clean(p) for p in (d.get("points") or []) if _clean(p)][:3]}

    left, right = side(spec.get("left")), side(spec.get("right"))
    chosen = layout if layout in ("list", "flow", "compare") else str(spec.get("layout", "list")).lower()

    # validate: fall back to "list" when the data for a layout is missing
    if chosen == "compare" and not (len(left["points"]) >= 2 and len(right["points"]) >= 2):
        chosen = "list"
    if chosen == "flow":
        points = points[:4]
        if len(points) < 3:
            chosen = "list"
    if chosen == "list":
        points = points[:3]
        if len(points) < 3:
            extra = [_clean(l)[:60] for l in lines[1:] if len(l) > 15]
            points = (points + extra)[:3]
    return {
        "layout": chosen,
        "label": (_clean(spec.get("label")) or "INSIGHT").upper()[:28],
        "title": title,
        "points": points,
        "left": left, "right": right,
        "photo_query": _clean(spec.get("photo_query")) or _clean(topic)[:40],
        "alt": _clean(spec.get("alt")) or f"Diagram: {title}",
    }


# ---------------------------------------------------------------- card ----
def _draw_label(draw, label, accent, x, y):
    f = _font(28, True)
    w = draw.textlength(label, font=f)
    draw.rounded_rectangle((x, y, x + w + 44, y + 56), radius=28, fill=accent)
    draw.text((x + 22, y + 10), label, font=f, fill=NAVY)


def _fit_title(draw, title, max_w, max_h, start=96, min_size=56, max_lines=4):
    for size in range(start, min_size - 1, -4):
        f = _font(size, True)
        lines = _wrap(draw, title, f, max_w)
        if len(lines) <= max_lines and len(lines) * int(size * 1.18) <= max_h:
            return f, lines, int(size * 1.18)
    f = _font(min_size, True)
    return f, _wrap(draw, title, f, max_w)[:max_lines], int(min_size * 1.18)


RED = (255, 107, 107)


def _list_body(draw, spec, accent, m, y):
    pf = _font(40)
    for i, p in enumerate(spec["points"], 1):
        draw.ellipse((m, y, m + 64, y + 64), fill=accent)
        nf = _font(34, True)
        nw = draw.textlength(str(i), font=nf)
        draw.text((m + 32 - nw / 2, y + 10), str(i), font=nf, fill=NAVY)
        plines = _wrap(draw, p, pf, SIZE - 2 * m - 100)[:2]
        ty = y + (4 if len(plines) == 2 else 10)
        for pl in plines:
            draw.text((m + 100, ty), pl, font=pf, fill=WHITE)
            ty += 50
        y += 64 + (44 if len(plines) < 2 else 74)


def _flow_body(draw, spec, accent, m, y):
    pts = spec["points"][:4]
    n = len(pts)
    gap = 44
    avail = (SIZE - 150) - y
    bh = max(80, min(120, (avail - gap * (n - 1)) // n))
    f = _font(36)
    for i, p in enumerate(pts):
        top = y + i * (bh + gap)
        draw.rounded_rectangle((m, top, SIZE - m, top + bh), radius=22, fill=NAVY_LIGHT)
        draw.rounded_rectangle((m, top, m + 10, top + bh), radius=5, fill=accent)
        cy = top + bh / 2
        draw.ellipse((m + 36, cy - 32, m + 100, cy + 32), fill=accent)
        nf = _font(34, True)
        draw.text((m + 68 - draw.textlength(str(i + 1), font=nf) / 2, cy - 22),
                  str(i + 1), font=nf, fill=NAVY)
        lines = _wrap(draw, p, f, SIZE - 2 * m - 160)[:2]
        ty = cy - len(lines) * 24
        for ln in lines:
            draw.text((m + 130, ty), ln, font=f, fill=WHITE)
            ty += 48
        if i < n - 1:  # arrow to the next step
            cx, y1, y2 = m + 68, top + bh + 8, top + bh + gap - 8
            draw.polygon([(cx - 15, y1), (cx + 15, y1), (cx, y2)], fill=accent)


def _compare_body(draw, spec, accent, m, y):
    gap = 70
    colw = (SIZE - 2 * m - gap) // 2
    bottom = SIZE - 150
    hf, pf = _font(36, True), _font(31)
    for side, x, col in ((spec["left"], m, RED), (spec["right"], m + colw + gap, accent)):
        draw.rounded_rectangle((x, y, x + colw, bottom), radius=24, fill=NAVY_LIGHT,
                               outline=col, width=4)
        draw.text((x + 28, y + 26), side["title"] or "", font=hf, fill=col)
        draw.line((x + 28, y + 84, x + colw - 28, y + 84), fill=col, width=3)
        py = y + 112
        for p in side["points"]:
            draw.ellipse((x + 28, py + 10, x + 46, py + 28), fill=col)
            lines = _wrap(draw, p, pf, colw - 110)[:3]
            for ln in lines:
                draw.text((x + 64, py), ln, font=pf, fill=WHITE)
                py += 42
            py += 34
    cx, cy = m + colw + gap // 2, (y + bottom) // 2
    draw.ellipse((cx - 34, cy - 34, cx + 34, cy + 34), fill=accent)
    vf = _font(26, True)
    draw.text((cx - draw.textlength("VS", font=vf) / 2, cy - 17), "VS", font=vf, fill=NAVY)


def render_card(spec: dict, author: str = "", accent=(255, 183, 3),
                background: Image.Image = None) -> bytes:
    img = Image.new("RGB", (SIZE, SIZE), NAVY)
    draw = ImageDraw.Draw(img)
    m = 80  # margin
    layout = spec.get("layout", "list")

    if background is not None:
        bg = background.convert("RGB")
        side = min(bg.size)
        bg = bg.crop(((bg.width - side) // 2, (bg.height - side) // 2,
                      (bg.width + side) // 2, (bg.height + side) // 2)).resize((SIZE, SIZE))
        overlay = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        for y in range(SIZE):  # darker toward the bottom for readable text
            od.line((0, y, SIZE, y), fill=(5, 10, 25, int(120 + 110 * y / SIZE)))
        img = Image.alpha_composite(bg.convert("RGBA"), overlay).convert("RGB")
        draw = ImageDraw.Draw(img)
    else:
        draw.ellipse((SIZE - 420, -260, SIZE + 240, 400), fill=NAVY_LIGHT)
        draw.ellipse((-260, SIZE - 380, 340, SIZE + 220), fill=NAVY_LIGHT)

    _draw_label(draw, spec["label"], accent, m, m)

    photo = background is not None
    if photo:
        f, lines, lh = _fit_title(draw, spec["title"], SIZE - 2 * m, 520)
        y = SIZE - 2 * m - len(lines) * lh - 190
    elif layout == "list":
        f, lines, lh = _fit_title(draw, spec["title"], SIZE - 2 * m, 330)
        y = 190
    else:  # flow / compare need more room for the diagram
        f, lines, lh = _fit_title(draw, spec["title"], SIZE - 2 * m, 250,
                                  start=76, min_size=50, max_lines=3)
        y = 185
    for ln in lines:
        draw.text((m, y), ln, font=f, fill=WHITE)
        y += lh
    y += 18
    draw.rounded_rectangle((m, y, m + 140, y + 10), radius=5, fill=accent)
    y += 44

    if not photo:
        if layout == "flow":
            _flow_body(draw, spec, accent, m, y)
        elif layout == "compare":
            _compare_body(draw, spec, accent, m, y)
        elif spec["points"]:
            _list_body(draw, spec, accent, m, y)

    # footer
    draw.line((m, SIZE - 110, SIZE - m, SIZE - 110), fill=(70, 82, 120), width=2)
    if author:
        draw.text((m, SIZE - 85), _clean(author), font=_font(30, True), fill=WHITE)
    tag = "Follow for more"
    tf = _font(26)
    draw.text((SIZE - m - draw.textlength(tag, font=tf), SIZE - 82), tag, font=tf, fill=MUTED)

    buf = io.BytesIO()
    img.save(buf, "PNG", optimize=True)
    return buf.getvalue()


# --------------------------------------------------------------- photo ----
def fetch_photo(query: str, api_key: str):
    """Return a PIL image from Pexels, or None."""
    if not api_key or not query:
        return None
    try:
        r = requests.get("https://api.pexels.com/v1/search",
                         params={"query": query, "per_page": 8, "orientation": "square"},
                         headers={"Authorization": api_key}, timeout=30)
        r.raise_for_status()
        photos = r.json().get("photos", [])
        if not photos:
            return None
        pick = random.choice(photos[:5])
        data = requests.get(pick["src"]["large"], timeout=60)
        data.raise_for_status()
        return Image.open(io.BytesIO(data.content))
    except Exception as e:
        print(f"Photo fetch failed ({e}); using infographic card instead.")
        return None


def build_image(chat_fn, post: str, topic: str, mode: str = "card", author: str = "",
                accent_hex: str = "", pexels_key: str = "", layout: str = "auto"):
    """Return (png_bytes, alt_text, title) or None when mode == 'none'."""
    if mode == "none":
        return None
    spec = make_spec(chat_fn, post, topic, layout)
    accent = _hex(accent_hex)
    background = fetch_photo(spec["photo_query"], pexels_key) if mode == "photo" else None
    png = render_card(spec, author=author, accent=accent, background=background)
    return png, spec["alt"], spec["title"]
