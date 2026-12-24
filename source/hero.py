"""The animated street at the top of the README: python source/hero.py [still file.png frame]

Built from the website's own layers: the empty street, the people, the car, the taxi and the portrait. Every moving
thing repeats exactly once per loop, so the picture has no jump."""
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageFont, ImageDraw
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
    """Two sheets of rain per frame, behind and in front of the portrait. Drops splash on the street."""
    rng = np.random.default_rng(11)
    rows, columns = np.mgrid[:PHOTO[1], :PHOTO[0]].astype(np.float32)
    sheets = np.zeros((2, FRAMES, PHOTO[1], PHOTO[0]), np.float32)
    for column in (np.arange(drops) + rng.uniform(0, 1, drops)) * PHOTO[0] / drops:
        near = rng.uniform(0, 1) ** 1.4
        ground, front = 545 + 400 * near + rng.uniform(-12, 12), near > .55 and not 930 < column < 1290  # none over the face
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
                sheets[int(front and age < landing), (first + age + again * FRAMES // repeats) % FRAMES][around] += light
    return np.clip(sheets, 0, .8)


def glass_name(street, centre, baseline, height, width):
    """MICHAEL GORDON as fogged glass standing in the street, like the GORDON GREY artwork."""
    font = ImageFont.truetype(str(HERE / "BodoniModa.ttf"), 800)
    font.set_variation_by_axes([11 if b"ptical" in axis["name"] else 640 for axis in font.get_variation_axes()])
    left, top, right, bottom = font.getbbox("MICHAEL GORDON", anchor="ls")
    big = Image.new("L", (right - left, bottom - top))
    ImageDraw.Draw(big).text((-left, -top), "MICHAEL GORDON", font=font, fill=255, anchor="ls")
    mask = Image.new("L", PHOTO)
    mask.paste(big.resize((width, height), Image.LANCZOS), (round(centre - width / 2), baseline - height))
    letters = np.asarray(mask, float)[..., None] / 255
    fog = gaussian_filter(np.random.default_rng(7).standard_normal(PHOTO[::-1]), 26)
    white = np.clip(.6 + .07 * fog / fog.std(), .42, .8)[..., None]
    glow = np.clip(gaussian_filter(street, (13, 13, 0)) * 1.4, 0, 150)
    shadow = .4 * gaussian_filter(letters, (9, 9, 0))
    return letters, glow * (1 - white) + 255 * white, shadow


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


def hero(name, crop, size, layout, narrow, words_at, sides, wanted):
    street = np.asarray(picture("poster").convert("RGB"), float)
    letters, glass, shadow = glass_name(street, *words_at)
    atlas, car, taxi = np.asarray(picture("walker"), float) / 255, picture("car"), picture("taxi")
    portrait = Image.new("RGBA", PHOTO)
    portrait.paste(picture("portrait"), PORTRAIT_AT)
    words = render("hero", layout, size[0] / layout[0], narrow).resize(size, Image.LANCZOS)
    y, x = np.mgrid[:size[1], :size[0]]
    x, y = x / size[0], y / size[1]
    dark = np.clip((y - .56) / .24, 0, 1) * .9 if narrow else np.clip((.6 - x) / .4, 0, 1) * np.clip((y - .5) / .3, 0, 1) * .72
    shade = np.zeros((size[1], size[0], 4), np.uint8)
    shade[..., :3], shade[..., 3] = 8, dark * 255
    shade, solid = Image.fromarray(shade, "RGBA"), fade(size, sides)
    behind, front = rainfall(150)
    rain_colour = np.array((225, 230, 238), float)
    frames = []
    for i in wanted:
        moving = Image.new("RGBA", PHOTO)
        traffic(moving, car, taxi, i)
        people(moving, atlas, i)
        layer = np.asarray(moving, float)
        out = street * (1 - shadow)
        out = out * (1 - letters) + glass * letters
        out = out * (1 - layer[..., 3:] / 255) + layer[..., :3] * layer[..., 3:] / 255
        wet = behind[i][..., None]
        out = out * (1 - wet) + rain_colour * wet
        glint = star(i)
        out = out * (1 - glint) + np.array((199, 220, 255), float) * glint
        scene = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).convert("RGBA")
        scene.alpha_composite(portrait)
        wet = front[i][..., None]
        out = np.asarray(scene.convert("RGB"), float) * (1 - wet) + rain_colour * wet
        frame = Image.fromarray(out.astype(np.uint8)).crop(crop).resize(size, Image.LANCZOS).convert("RGBA")
        frame.alpha_composite(shade)
        frame.alpha_composite(words)
        frame.putalpha(solid)
        frames.append(frame)
    return frames


WIDE = ("street", (0, 45, 1672, 921), (1200, 629), (850, 445), False, (836, 352, 172, 1500), (70, 40, 70, 90))
PHONE = ("street-phone", (800, 30, 1672, 941), (800, 836), (520, 543), True, (1236, 262, 92, 800), (40, 30, 40, 70))


def main():
    if sys.argv[1:2] == ["still"]:
        for spec, tag in ((WIDE, "wide"), (PHONE, "phone")):
            hero(*spec, [int(sys.argv[3])])[0].save(f"{sys.argv[2]}-{tag}.png")
        return
    spec = {"wide": WIDE, "phone": PHONE}[sys.argv[1]]  # one at a time, so both can run side by side
    frames = hero(*spec, range(FRAMES))
    out = HERE.parent / spec[0]
    frames[0].save(f"{out}.webp", save_all=True, append_images=frames[1:], duration=FRAME_MS, loop=0, quality=58, alpha_quality=80, method=4, kmin=0, kmax=0)
    frames[20].save(f"{out}-still.webp", quality=85)


if __name__ == "__main__":
    main()
