"""The animated street at the top of the README: python source/hero.py wide|phone [quick]

An SVG of three layers: the moving street, the name spelled by falling tildes, and the portrait with the words. The
street is an animated picture that repeats without a jump, the tildes are CSS. "quick" keeps the street still."""
import base64
import io
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

from build import render

HERE = Path(__file__).parent
FRAMES, FRAME_MS = 60, 80
SECONDS = FRAMES * FRAME_MS / 1000
PHOTO = 1672, 941
PORTRAIT_AT = 724, 270  # photo pixel of the portrait's corner
STAR = 1215, 150
# Photo measurements shared with the website (js/scene/projection.js and js/effects/Traffic.js there)
CENTRE_X, HORIZON, PIXELS_PER_METRE, EYE_HEIGHT = 836, 465, 1136, 1.6
PACE, STRIDE, NEAR, FAR = 1.25, 1.45, 4, 31
CELL, FEET, STEPS, KINDS = (1.4, 3.1), .742, 8, 6  # walker.webp: metres per cell, ground line, columns, rows
# metres left of the camera, row of walker.webp, 1 walks away and -1 towards us, size, metres of head start
FILES = [(-4.4, 0, 1, 1.05, .5), (-5.1, 2, 1, .98, 3.4), (-5.8, 1, -1, 1, 1.6), (-6.5, 3, -1, 1.06, 4.6)]
SPLASH = 5  # frames
CYCLE = 20  # seconds: the name, then M41G
SWEEP = 1.5  # seconds from the first letter's tildes to the last's


def picture(name):
    return Image.open(HERE / "scene" / f"{name}.webp").convert("RGBA")


def place(canvas, sprite, x, z, width, height, feet, opacity=1.0):
    """Stands a sprite on the road, x metres right of and z metres ahead of the camera."""
    scale = PIXELS_PER_METRE / z
    w, h = width * scale, height * scale
    layer = sprite.resize((max(1, round(w)), max(1, round(h))), Image.LANCZOS)
    if opacity < 1:
        layer.putalpha(layer.getchannel("A").point(lambda v: round(v * opacity)))
    left, top = CENTRE_X + x * scale - w / 2, HORIZON + EYE_HEIGHT * scale - h * feet
    canvas.alpha_composite(layer.transform(PHOTO, Image.Transform.AFFINE, (1, 0, -left, 0, 1, -top), Image.Resampling.BILINEAR))


def people(canvas, atlas, i):
    """In each file everyone looks alike and stands one loop's walk apart, so all end where the next one began."""
    high, wide = atlas.shape[0] // KINDS, atlas.shape[1] // STEPS
    gap = PACE * SECONDS
    crowd = []
    for x, kind, way, size, start in FILES:
        z = (start + way * gap * i / FRAMES) % gap
        while z < FAR:
            if z > NEAR:
                crowd.append((z, x, kind, way, size))
            z += gap
    for z, x, kind, way, size in sorted(crowd, reverse=True):
        step = way * z / (STRIDE * size) * STEPS % STEPS
        now, then = (atlas[kind * high:(kind + 1) * high, c * wide:(c + 1) * wide] for c in (int(step), (int(step) + 1) % STEPS))
        person = now * (1 - step % 1) + then * (step % 1)
        person[..., 3] = 1 - (1 - person[..., 3]) ** 1.8
        person = Image.fromarray((person * 255).astype(np.uint8), "RGBA")
        if way < 0:
            person = person.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        place(canvas, person, x, z, CELL[0] * size, CELL[1] * size, FEET, min(1, (FAR - z) / 3))


def traffic(canvas, car, taxi, i):
    t = i / FRAMES
    z = 27 - 7.7 * t  # the headlight car comes towards us, then fades and comes again
    fade = min(1, t / .18, (1 - t) / .18)
    if fade > 0:
        place(canvas, car, (818 - CENTRE_X) * 21.64 / PIXELS_PER_METRE - (27 - z) * .17, z, 4.495, 3.238, .547, fade * .92)
    column = 2010 - 960 * t  # the taxi drives off behind the portrait
    fade = min(1, max(0, (column - 1180) / 260))
    if fade > 0:
        place(canvas, taxi, (column - CENTRE_X) * 8.077 / PIXELS_PER_METRE, 8.077, 3.925, 2.987, .7, fade * .9)


def rainfall(drops):
    """One sheet of rain per frame. Drops splash on the street."""
    rng = np.random.default_rng(11)
    rows, columns = np.mgrid[:PHOTO[1], :PHOTO[0]].astype(np.float32)
    sheets = np.zeros((FRAMES, PHOTO[1], PHOTO[0]), np.float32)
    for column in (np.arange(drops) + rng.uniform(0, 1, drops)) * PHOTO[0] / drops:
        near = rng.uniform(0, 1) ** 1.4
        ground = 545 + 400 * near + rng.uniform(-12, 12)
        length, speed, width = 26 + 62 * near, 34 + 30 * near, .7 + .6 * near
        repeats = 2  # each drop falls twice a loop
        first, landing = rng.integers(FRAMES), int(np.ceil((ground + length) / speed))
        around = np.s_[:, max(0, int(column) - 48):int(column) + 49]
        yy, xx = rows[around], columns[around]
        for age in range(landing + SPLASH):
            if age < landing:
                along = (age * speed - yy) / length  # 0 at the bright head, 1 at the faint tail
                across = xx - (column + (ground - yy) * .04)
                light = (.2 + .4 * near) * np.exp(-(across / width) ** 2) * np.clip(1 - along, 0, 1) ** 1.3 * np.clip(along * length, 0, 1) * (yy < ground)
            elif ground < PHOTO[1]:
                t = (age - landing + 1) / SPLASH
                size, fade = 1 + 1.6 * near, (1 - t) ** .7 if t < 1 else .12
                light = .4 * fade * np.exp(-((np.hypot((xx - column) / 3.2, yy - ground) - 3.6 * size * t) / .8) ** 2)
                for side in (-1, -.25, .8):  # droplets thrown up by the hit
                    up = 9 * size * (1.7 - abs(side) * .6) * t * (1.15 - t)
                    light = light + .7 * fade * np.exp(-((xx - column - side * 8 * size * t) ** 2 + (yy - ground + up) ** 2) / 1.1)
            else:
                continue
            for again in range(repeats):
                sheets[(first + age + again * FRAMES // repeats) % FRAMES][around] += light
    return np.clip(sheets, 0, .8)


def glass(street, text, tint, centre, baseline, height, width):
    """Text as fogged glass standing in the street, like the GORDON GREY artwork. A transparent layer of the photo."""
    font = ImageFont.truetype(str(HERE / "BodoniModa.ttf"), 800)
    font.set_variation_by_axes([11 if b"ptical" in axis["name"] else 640 for axis in font.get_variation_axes()])
    left, top, right, bottom = font.getbbox(text, anchor="ls")
    big = Image.new("L", (right - left, bottom - top))
    ImageDraw.Draw(big).text((-left, -top), text, font=font, fill=255, anchor="ls")
    mask = Image.new("L", PHOTO)
    mask.paste(big.resize((width, height), Image.LANCZOS), (round(centre - width / 2), baseline - height))
    fog = gaussian_filter(np.random.default_rng(7).standard_normal(PHOTO[::-1]), 26)
    white = np.clip(.62 + .07 * fog / fog.std(), .44, .82)[..., None]
    glow = np.clip(gaussian_filter(street, (13, 13, 0)) * 1.4, 0, 150)
    layer = Image.fromarray(np.clip(glow * (1 - white) + np.array(tint, float) * white, 0, 255).astype(np.uint8)).convert("RGBA")
    layer.putalpha(mask)
    return layer


def star(i):
    x, y = np.meshgrid(np.arange(PHOTO[0], dtype=np.float32) - STAR[0], np.arange(PHOTO[1], dtype=np.float32) - STAR[1])
    glow = .8 + .3 * math.sin(4 * math.pi * i / FRAMES)
    light = np.exp(-(x**2 + y**2) / 14) + .3 * np.exp(-(x**2 + y**2) / 260) + .8 * (np.exp(-np.abs(y) / 15 - x**2 / 1.6) + np.exp(-np.abs(x) / 15 - y**2 / 1.6))
    return np.clip(light * glow, 0, 1)[..., None]


def fade(size, sides):
    """Transparency towards the edges, so the street melts into the page on GitHub's dark and light themes alike."""
    y, x = np.mgrid[:size[1], :size[0]].astype(float)
    solid = np.ones(size[::-1])
    for at, reach in zip((x, y, size[0] - 1 - x, size[1] - 1 - y), sides):
        d = np.clip(at / reach, 0, 1)
        solid *= d * d * (3 - 2 * d)
    return Image.fromarray((solid * 255).astype(np.uint8))


def embed(frames, box=(0, 0), **options):
    """A picture as an SVG image element at its spot."""
    data = io.BytesIO()
    more = {"save_all": True, "append_images": frames[1:], "duration": FRAME_MS, "loop": 0, "kmin": 0, "kmax": 0} if len(frames) > 1 else {}
    frames[0].save(data, "WEBP", method=4, **more, **options)
    code = base64.b64encode(data.getvalue()).decode()
    return f'<image x="{box[0]}" y="{box[1]}" width="{frames[0].width}" height="{frames[0].height}" href="data:image/webp;base64,{code}"/>'


def spelled(layer, kind, step):
    """The glass word plus the tildes that rain down into its shape, letter by letter."""
    left, top, right, bottom = layer.getbbox()
    alpha = np.asarray(layer.getchannel("A"), float) / 255
    rng = np.random.default_rng(4)
    tildes = []
    for x in np.arange(left + step[0] / 2, right, step[0]):
        for y in np.arange(top + step[1] / 2, bottom, step[1]):
            cell = alpha[int(y - step[1] / 2):int(y + step[1] / 2) + 1, int(x - step[0] / 2):int(x + step[0] / 2) + 1]
            if cell.mean() > .3:
                delay = (x - left) / (right - left) * SWEEP + rng.uniform(0, .55)
                tildes.append(f'<use href="#t" x="{x:.0f}" y="{y:.0f}" style="--d:{delay:.2f}s"/>')
    word = embed([layer.crop((left, top, right, bottom))], (left, top), quality=88)
    return f'<g class="{kind}"><g class="drops">{"".join(tildes)}</g><g class="word">{word}</g></g>'


def tilde_rain(size, count):
    """Streaks of tildes, each fading out towards its tail."""
    rng = np.random.default_rng(21)
    streaks = []
    for x in (np.arange(count) + rng.uniform(.1, .9, count)) * size[0] / count:
        near = rng.uniform(0, 1)
        length = 5 + int(near * 5)
        tail = "".join(f'<use href="#t" y="{-k * 11}" opacity="{(1 - k / length) ** 1.5:.2f}"/>' for k in range(length))
        seconds = 4.6 - 2.4 * near
        streaks.append(f'<g transform="translate({x:.0f} 0) scale({.6 + .6 * near:.2f})" opacity="{.3 + .45 * near:.2f}">'
                       f'<g class="streak" style="animation-duration:{seconds:.2f}s;animation-delay:-{rng.uniform(0, seconds):.2f}s">{tail}</g></g>')
    return "".join(streaks)


def style(size):
    fall = f"{CYCLE}s linear infinite backwards"
    return f"""<style>
.streak{{animation:streak 4s linear infinite}}
@keyframes streak{{0%{{transform:translateY(-40px);opacity:0}}12%{{opacity:1}}70%{{opacity:1}}100%{{transform:translateY({size[1] * 1.15:.0f}px);opacity:0}}}}
.drops use{{animation:{fall};animation-delay:calc(var(--at) + var(--d))}}
.word{{animation:{fall};animation-delay:var(--at)}}
.name{{--at:0s;fill:#e9edf5}} .tag{{--at:{CYCLE * .63:.1f}s;fill:#8fc4ff}}
.name use{{animation-name:nd}} .name .word{{animation-name:nw}} .tag use{{animation-name:td}} .tag .word{{animation-name:tw}}
@keyframes nd{{{drops(50)}}}
@keyframes td{{{drops(24)}}}
@keyframes nw{{{word(50)}}}
@keyframes tw{{{word(24)}}}
</style>"""


def drops(leave):
    """A tilde falls into place, dims while the glass shows, then falls on. Percent of the cycle."""
    return (f"0%{{transform:translateY(-190px);opacity:0;animation-timing-function:cubic-bezier(.3,.1,.5,1)}}2%{{opacity:.8}}5.5%{{transform:none;opacity:1}}"
            f"15%{{transform:none;opacity:1}}20%{{transform:none;opacity:0}}{leave - 4}%{{transform:none;opacity:0}}"
            f"{leave}%{{transform:none;opacity:1;animation-timing-function:cubic-bezier(.6,0,.9,.5)}}{leave + 6}%,100%{{transform:translateY(230px);opacity:0}}")


def word(leave):
    return f"0%,14%{{opacity:0}}20%,{leave - 3}%{{opacity:1}}{leave + 3}%,100%{{opacity:0}}"


def hero(name, crop, size, layout, narrow, words_at, tag_at, sides, step):
    street = np.asarray(picture("poster").convert("RGB"), float)
    solid = fade(size, sides)

    def fit(layer):
        layer = layer.crop(crop).resize(size, Image.LANCZOS)
        layer.putalpha(ImageChops.multiply(layer.getchannel("A"), solid))
        return layer

    y, x = np.mgrid[:size[1], :size[0]]
    x, y = x / size[0], y / size[1]
    dark = np.clip((y - .56) / .24, 0, 1) * .9 if narrow else np.clip((.6 - x) / .4, 0, 1) * np.clip((y - .5) / .3, 0, 1) * .72
    shade = np.zeros((size[1], size[0], 4), np.uint8)
    shade[..., :3], shade[..., 3] = 8, dark * 255
    portrait = Image.new("RGBA", PHOTO)
    portrait.paste(picture("portrait"), PORTRAIT_AT)
    top = portrait.crop(crop).resize(size, Image.LANCZOS)
    top.alpha_composite(Image.fromarray(shade, "RGBA"))
    top.alpha_composite(render("hero", layout, size[0] / layout[0], narrow).resize(size, Image.LANCZOS))
    top.putalpha(ImageChops.multiply(top.getchannel("A"), solid))

    atlas, car, taxi = np.asarray(picture("walker"), float) / 255, picture("car"), picture("taxi")
    rain, rain_colour = rainfall(70), np.array((225, 230, 238), float)
    frames = []
    for i in [20] if "quick" in sys.argv else range(FRAMES):
        moving = Image.new("RGBA", PHOTO)
        traffic(moving, car, taxi, i)
        people(moving, atlas, i)
        layer = np.asarray(moving, float)
        out = street * (1 - layer[..., 3:] / 255) + layer[..., :3] * layer[..., 3:] / 255
        for light, colour in ((rain[i][..., None], rain_colour), (star(i), np.array((199, 220, 255), float))):
            out = out * (1 - light) + colour * light
        frames.append(fit(Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).convert("RGBA")))

    names = [spelled(fit(glass(street, text, tint, *at)), kind, step) for text, tint, at, kind in
             (("MICHAEL GORDON", (255, 255, 255), words_at, "name"), ("M41G", (190, 220, 255), tag_at, "tag"))]
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size[0]} {size[1]}" width="{size[0]}" height="{size[1]}">{style(size)}'
           '<defs><path id="t" d="M-5 1.2C-4-2.2-1.8-2.4 0-.4 1.8 1.6 4 1.4 5-2L5-.2C4 3 1.8 3.4 0 1.4-1.8-.6-4-.4-5 3Z"/></defs>'
           f'{embed(frames, quality=46, alpha_quality=70)}<g fill="#dfe8f6">{tilde_rain(size, size[0] // 18)}</g>{"".join(names)}'
           f'{embed([top], quality=86)}</svg>')
    (HERE.parent / f"{name}.svg").write_text(svg, encoding="utf-8")


WIDE = ("street", (0, 45, 1672, 921), (1200, 629), (850, 445), False, (836, 352, 172, 1500), (560, 352, 172, 600), (70, 40, 70, 90), (10.5, 8))
PHONE = ("street-phone", (800, 30, 1672, 941), (800, 836), (520, 543), True, (1236, 262, 92, 800), (1236, 262, 92, 300), (40, 30, 40, 70), (10, 7.5))

if __name__ == "__main__":
    hero(*{"wide": WIDE, "phone": PHONE}[sys.argv[1]])
