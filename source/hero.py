"""The animated street at the top of the README: python source/hero.py wide|phone [quick]

An SVG of layers: the empty street, the people and cars, the ASCII rain that spells the name, and the portrait with
the words. People and cars are a small animated picture that repeats without a jump, the characters are CSS. "quick"
keeps them still. The file has to stay small, because browsers show an SVG only once all of it has arrived."""
import base64
import io
import math
import sys
from html import escape
from pathlib import Path
from xml.etree import ElementTree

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
CYCLE = 20  # seconds: the name, then M41G
SWEEP = 1.5  # seconds from the first letter's rain to the last's
SOFT = 2  # people and cars are blurry anyway, so they are stored at half size
CELL_SIZE = 7, 12  # pixels of one character
SHAPES = "#%@HX|/\\()_-=+:'.,LTJ7"  # what the letters may be drawn with
DENSE = "#%@&$8MW"  # full cells pick one of these in turn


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


def star():
    x, y = np.meshgrid(np.arange(PHOTO[0], dtype=np.float32) - STAR[0], np.arange(PHOTO[1], dtype=np.float32) - STAR[1])
    light = np.exp(-(x**2 + y**2) / 14) + .3 * np.exp(-(x**2 + y**2) / 260) + .8 * (np.exp(-np.abs(y) / 15 - x**2 / 1.6) + np.exp(-np.abs(x) / 15 - y**2 / 1.6))
    layer = Image.new("RGBA", PHOTO, (199, 220, 255, 255))
    layer.putalpha(Image.fromarray((np.clip(light, 0, 1) * 255).astype(np.uint8)))
    return layer


def fade(size, sides):
    """Transparency towards the edges, so the street melts into the page on GitHub's dark and light themes alike."""
    y, x = np.mgrid[:size[1], :size[0]].astype(float)
    solid = np.ones(size[::-1])
    for at, reach in zip((x, y, size[0] - 1 - x, size[1] - 1 - y), sides):
        d = np.clip(at / reach, 0, 1)
        solid *= d * d * (3 - 2 * d)
    return Image.fromarray((solid * 255).astype(np.uint8))


def embed(frames, box=(0, 0), zoom=1, **options):
    """A picture as an SVG image element at its spot."""
    data = io.BytesIO()
    more = {"save_all": True, "append_images": frames[1:], "duration": FRAME_MS, "loop": 0, "kmin": 30, "kmax": 60, "allow_mixed": True} if len(frames) > 1 else {}
    frames[0].save(data, "WEBP", method=4, **more, **options)
    code = base64.b64encode(data.getvalue()).decode()
    return f'<image x="{box[0]}" y="{box[1]}" width="{frames[0].width * zoom:g}" height="{frames[0].height * zoom:g}" href="data:image/webp;base64,{code}"/>'


def ascii_art(alpha):
    """The character that looks most like each cell of the picture, as (column, row, character)."""
    font = ImageFont.truetype("consola.ttf", 13)
    glyphs = []
    for shape in SHAPES:
        cell = Image.new("L", CELL_SIZE)
        ImageDraw.Draw(cell).text((CELL_SIZE[0] / 2, CELL_SIZE[1] - 3), shape, font=font, fill=255, anchor="ms")
        glyphs.append(gaussian_filter(np.asarray(cell, float) / 255, .8))
    for row in range(alpha.shape[0] // CELL_SIZE[1]):
        for column in range(alpha.shape[1] // CELL_SIZE[0]):
            cell = alpha[row * CELL_SIZE[1]:(row + 1) * CELL_SIZE[1], column * CELL_SIZE[0]:(column + 1) * CELL_SIZE[0]]
            if cell.mean() > .8:
                yield column, row, DENSE[(row * 5 + column * 3 + row * column) % len(DENSE)]
            elif cell.mean() > .12:
                soft = gaussian_filter(cell, .8) * .8
                yield column, row, SHAPES[int(np.argmin([((soft - glyph) ** 2).sum() for glyph in glyphs]))]


def spelled(layer, kind):
    """The glass word plus the ASCII characters that rain down into its shape, letter by letter."""
    left, top, right, bottom = layer.getbbox()
    rng = np.random.default_rng(4)
    characters = []
    for column, row, shape in ascii_art(np.asarray(layer.getchannel("A"), float)[top:bottom + CELL_SIZE[1], left:right + CELL_SIZE[0]] / 255):
        x = column * CELL_SIZE[0] + CELL_SIZE[0] / 2
        delay = x / (right - left) * SWEEP + rng.uniform(0, .55)
        characters.append(f'<text x="{left + x:.1f}" y="{top + (row + 1) * CELL_SIZE[1] - 3}" style="--d:{delay:.2f}s">{escape(shape)}</text>')
    word = embed([layer.crop((left, top, right, bottom))], (left, top), quality=88)
    return f'<g class="{kind}"><g class="drops">{"".join(characters)}</g><g class="word">{word}</g></g>'


def ascii_rain(size, count):
    """Drops of | : ' . that hit the street and splash into ripples. Near drops are bigger, faster and land lower."""
    rng = np.random.default_rng(21)
    drops_ = []
    for x in rng.permutation((np.arange(count) + rng.uniform(.1, .9, count)) * size[0] / count):
        near = rng.uniform(0, 1)
        tail = "|!|:|!:"[:2 + int(near * 5)] + ":'."
        streak = "".join(f'<text y="{-k * 15}" opacity="{1 - k / len(tail) * .85:.2f}">{shape}</text>' for k, shape in enumerate(tail))
        zoom, seconds = .65 + .6 * near, 3.4 - 1.5 * near
        ground = size[1] * (.62 + .3 * near)
        timing = f"animation-duration:{seconds:.2f}s;animation-delay:-{rng.uniform(0, seconds):.2f}s"
        ripples = "".join(f'<text class="r{k}" style="{timing}">{shape}</text>' for k, shape in enumerate(("'|'", "(~)", "( ~ )", "(  .  )")))
        drops_.append(f'<g transform="translate({x:.0f} {ground:.0f}) scale({zoom:.2f})" opacity="{.45 + .5 * near:.2f}">'
                      f'<g class="streak" style="--g:{-(ground + 40) / zoom:.0f}px;{timing}">{streak}</g>{ripples}</g>')
    return "".join(drops_)


def style(size):
    fall = f"{CYCLE}s linear infinite backwards"
    return f"""<style>
text{{font:13px Consolas,Menlo,"DejaVu Sans Mono",monospace;text-anchor:middle;white-space:pre}}
.star{{animation:star 4s ease-in-out infinite alternate}}@keyframes star{{0%{{opacity:.45}}100%{{opacity:1}}}}
.streak{{animation:streak 3s linear infinite}}
@keyframes streak{{0%{{transform:translateY(var(--g));opacity:1}}76%{{transform:none;opacity:1}}77%,100%{{transform:none;opacity:0}}}}
{ripple_steps()}
.drops text{{animation:{fall};animation-delay:calc(var(--at) + var(--d))}}
.word{{animation:{fall};animation-delay:var(--at)}}
.name{{--at:0s;fill:#e9edf5}} .tag{{--at:{CYCLE * .63:.1f}s;fill:#8fc4ff}}
.name text{{animation-name:nd}} .name .word{{animation-name:nw}} .tag text{{animation-name:td}} .tag .word{{animation-name:tw}}
@keyframes nd{{{drops(50)}}}
@keyframes td{{{drops(24)}}}
@keyframes nw{{{word(50)}}}
@keyframes tw{{{word(24)}}}
</style>"""


def ripple_steps():
    """Shows the four splash characters one after another once the drop has landed."""
    marks = 76, 82, 88, 94, 100
    return "\n".join(f".r{k}{{animation:r{k} 3s step-end infinite}}@keyframes r{k}{{0%{{opacity:0}}{marks[k]}%{{opacity:{1 - k * .22:.2f}}}{marks[k + 1]}%{{opacity:0}}}}" for k in range(4))


def drops(leave):
    """A character falls into place, dims while the glass shows, then falls on. Percent of the cycle."""
    return (f"0%{{transform:translateY(-190px);opacity:0;animation-timing-function:cubic-bezier(.3,.1,.5,1)}}2%{{opacity:.8}}5.5%{{transform:none;opacity:1}}"
            f"15%{{transform:none;opacity:1}}20%{{transform:none;opacity:0}}{leave - 4}%{{transform:none;opacity:0}}"
            f"{leave}%{{transform:none;opacity:1;animation-timing-function:cubic-bezier(.6,0,.9,.5)}}{leave + 6}%,100%{{transform:translateY(230px);opacity:0}}")


def word(leave):
    return f"0%,14%{{opacity:0}}20%,{leave - 3}%{{opacity:1}}{leave + 3}%,100%{{opacity:0}}"


def hero(name, crop, size, layout, narrow, words_at, tag_at, sides):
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
    frames = []
    for i in [20] if "quick" in sys.argv else range(FRAMES):
        moving = Image.new("RGBA", PHOTO)
        traffic(moving, car, taxi, i)
        people(moving, atlas, i)
        frames.append(fit(moving))
    busy = np.max([np.asarray(f.getchannel("A")) for f in frames], axis=0).max(1).nonzero()[0]
    first, last = int(busy[0]) // SOFT * SOFT, int(busy[-1]) + 1
    frames = [f.crop((0, first, size[0], last)).resize((size[0] // SOFT, (last - first) // SOFT), Image.LANCZOS) for f in frames]
    glint = fit(star())
    spot = glint.getbbox()

    names = [spelled(fit(glass(street, text, tint, *at)), kind) for text, tint, at, kind in
             (("MICHAEL GORDON", (255, 255, 255), words_at, "name"), ("M41G", (190, 220, 255), tag_at, "tag"))]
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size[0]} {size[1]}" width="{size[0]}" height="{size[1]}">{style(size)}'
           f'{embed([fit(picture("poster"))], quality=80)}{embed(frames, (0, first), SOFT, quality=60, alpha_quality=70)}'
           f'<g class="star">{embed([glint.crop(spot)], spot[:2], quality=90)}</g>'
           f'<g fill="#dfe8f6">{ascii_rain(size, size[0] // 13)}</g>{"".join(names)}'
           f'{embed([top], quality=86)}</svg>')
    ElementTree.fromstring(svg)  # browsers show nothing at all if the SVG has a mistake
    (HERE.parent / f"{name}.svg").write_text(svg, encoding="utf-8")


WIDE = ("street", (0, 45, 1672, 921), (1200, 629), (850, 445), False, (836, 352, 172, 1500), (560, 352, 172, 600), (70, 40, 70, 90))
PHONE = ("street-phone", (800, 30, 1672, 941), (800, 836), (520, 543), True, (1236, 262, 92, 800), (1236, 262, 92, 300), (40, 30, 40, 70))

if __name__ == "__main__":
    hero(*{"wide": WIDE, "phone": PHONE}[sys.argv[1]])
