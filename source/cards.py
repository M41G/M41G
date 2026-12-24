"""Makes the animated project cards of the README: python source/cards.py [still file.png frame]

The demos are drawings, not recordings."""
import math
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import gaussian_filter

from build import HERE, render

FRAMES, FRAME_MS = 72, 80
SCREEN = 856, 448  # pixels of a demo
INK, BLUE, AMBER = (237, 235, 230), (90, 156, 240), (255, 160, 80)
LIMIT = 1.0, 1.95  # how far the camera can go without and with Vastior


def ease(t, start, end):
    t = min(1, max(0, (t - start) / (end - start)))
    return t * t * (3 - 2 * t)


def font(size):
    return ImageFont.truetype(str(HERE / "DMSans_400Regular.ttf"), size)


def rounded(size, radius):
    mask = Image.new("L", (size[0] * 3, size[1] * 3))
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, size[0] * 3 - 1, size[1] * 3 - 1), radius * 3, fill=255)
    return mask.resize(size, Image.LANCZOS)


def window(size, title):
    """An app window: title bar with three dots."""
    pane = Image.new("RGBA", size, (24, 26, 32, 255))
    pen = ImageDraw.Draw(pane)
    pen.rectangle((0, 0, size[0], 30), fill=(38, 41, 50))
    for k in range(3):
        pen.ellipse((size[0] - 24 - k * 20, 11, size[0] - 16 - k * 20, 19), fill=(110, 114, 126))
    pen.text((14, 15), title, font=font(14), fill=(190, 190, 192), anchor="lm")
    return pane


def finish(pane, radius=10):
    pane.putalpha(rounded(pane.size, radius))
    ImageDraw.Draw(pane).rounded_rectangle((0, 0, pane.width - 1, pane.height - 1), radius, outline=(255, 255, 255, 60))
    return pane


def treasure_map(size):
    y, x = np.mgrid[:size[1], :size[0]].astype(float)
    hills = gaussian_filter(np.random.default_rng(5).standard_normal(size[::-1]), 26)
    hills /= hills.std()
    land = np.where(hills[..., None] > -.25, (64, 92, 78), (34, 58, 88)) + 10 * np.sin(hills * 9)[..., None]
    picture = Image.fromarray(np.clip(land, 0, 255).astype(np.uint8)).convert("RGBA")
    pen = ImageDraw.Draw(picture)
    route = [(size[0] * (.1 + .78 * k / 40), size[1] * (.72 - .42 * k / 40 + .13 * math.sin(k / 5))) for k in range(41)]
    for a, b in list(zip(route, route[1:]))[::2]:
        pen.line((a, b), fill=(242, 193, 78), width=4)
    x, y = route[-1]
    pen.line((x - 9, y - 9, x + 9, y + 9), fill=(240, 74, 60), width=5)
    pen.line((x - 9, y + 9, x + 9, y - 9), fill=(240, 74, 60), width=5)
    return picture


def cursor(canvas, x, y):
    shape = [(0, 0), (0, 25), (6, 20), (10, 29), (14, 27), (10, 18), (18, 18)]
    ImageDraw.Draw(canvas).polygon([(x + a, y + b) for a, b in shape], fill=(250, 250, 250), outline=(15, 15, 18))


def pinsnip():
    """A box is dragged over a map, becomes a floating window, and stays on top when a game opens."""
    photo = Image.open(HERE / "scene" / "poster.webp").convert("RGB").crop((100, 130, 1572, 900))
    desk = photo.resize(SCREEN, Image.LANCZOS).filter(ImageFilter.GaussianBlur(5)).point(lambda v: round(v * .5)).convert("RGBA")
    chart = treasure_map((330, 190))
    guide = window((560, 350), "Treasure guide")
    guide.paste(chart, (24, 52))
    pen = ImageDraw.Draw(guide)
    for k, wide in enumerate((150, 172, 128, 164, 0, 170, 140, 160)):
        if wide:
            pen.rounded_rectangle((376, 56 + k * 24, 376 + wide, 65 + k * 24), 4, fill=(82, 86, 98))
    for k, wide in enumerate((500, 460, 390)):
        pen.rounded_rectangle((24, 264 + k * 24, 24 + wide, 273 + k * 24), 4, fill=(66, 70, 81))
    finish(guide)
    game = window((720, 400), "Game")
    game.paste(photo.resize((720, 376), Image.LANCZOS), (0, 30))
    pen = ImageDraw.Draw(game)
    pen.rounded_rectangle((24, 366, 224, 376), 5, fill=(40, 40, 44))
    pen.rounded_rectangle((24, 366, 174, 376), 5, fill=(224, 40, 74))
    finish(game)
    guide_at, box = (52, 46), (76, 98, 406, 288)
    pin_at = 500, 36
    snip = Image.new("RGBA", (chart.width + 6, chart.height + 6), BLUE + (255,))
    snip.paste(chart, (3, 3))
    snip.putalpha(rounded(snip.size, 6))
    frames = []
    for i in range(FRAMES):
        t = i / FRAMES
        frame = desk.copy()
        frame.alpha_composite(guide, guide_at)
        drag, lift, open_game = ease(t, .1, .27), ease(t, .33, .48), ease(t, .54, .66)
        if open_game:
            frame.alpha_composite(game, (68, round(24 + (1 - open_game) * 430)))
        x, y = box[0] + (box[2] - box[0]) * drag, box[1] + (box[3] - box[1]) * drag
        if .06 < t < .33:
            veil = Image.new("RGBA", SCREEN, (0, 0, 0, round(120 * ease(t, .06, .1))))
            pen = ImageDraw.Draw(veil)
            if drag:
                pen.rectangle((box[0], box[1], x, y), fill=(0, 0, 0, 0), outline=BLUE + (255,), width=3)
            frame.alpha_composite(veil)
        if t >= .33:
            at = [round(a + (b - a) * lift) for a, b in zip((box[0] - 3, box[1] - 3), pin_at)]
            frame.alpha_composite(snip, at)
            x, y = at[0] + 170, at[1] + 90
        if t < .1:
            x, y = 240 + (box[0] - 240) * ease(t, 0, .1), 330 + (box[1] - 330) * ease(t, 0, .1)
        if t < .54:
            cursor(frame, x, y)
        frames.append(frame)
    return [Image.blend(f, frames[0], ease(i / FRAMES, .92, 1)) for i, f in enumerate(frames)]


def ground(size):
    """A dark stone floor seen from above, lit by fires."""
    rng = np.random.default_rng(3)
    y, x = np.mgrid[:size[1], :size[0]].astype(float)
    row = (y + x * .5) // 34
    column = (x - y * 2 + (row % 2) * 34) // 68
    tone = rng.uniform(.75, 1.1, 4096)[((row * 71 + column * 13) % 4096).astype(int)]
    seam = np.minimum((y + x * .5) % 34, (x - y * 2 + (row % 2) * 34) % 68 / 2) < 1.6
    rough = gaussian_filter(rng.standard_normal(size[::-1]), 3)
    floor = 74 * tone * (1 - .45 * seam) + 7 * rough / rough.std()
    middle = size[0] / 2, size[1] / 2
    fires = [(middle[0] + a, middle[1] + b) for a, b in ((-330, -130), (360, 150), (-560, 260), (590, -250), (60, -330), (-120, 330))]
    light = .16 + .85 * np.exp(-((x - middle[0]) ** 2 + (y - middle[1]) ** 2) / 190**2)
    out = floor[..., None] * light[..., None] * np.array((.92, .96, 1.1))
    for a, b in fires:
        warm = np.exp(-((x - a) ** 2 + (y - b) ** 2) / 120**2)[..., None]
        core = np.exp(-((x - a) ** 2 + (y - b) ** 2) / 90)[..., None]
        out = out + floor[..., None] * warm * np.array((1.5, .85, .4)) + core * np.array((255, 190, 100))
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).convert("RGBA")


def vastior():
    """The camera pulls out past the game's own limit, and the monsters come into view."""
    size = round(SCREEN[0] * 2.1), round(SCREEN[1] * 2.1)
    floor, middle = ground(size), (size[0] / 2, size[1] / 2)
    rng = np.random.default_rng(12)
    angles = np.linspace(0, 2 * math.pi, 15)[:-1] + rng.uniform(-.15, .15, 14)
    monsters = [(1.0 + .42 * rng.uniform(), a, rng.uniform(0, 6)) for a in angles]
    frames = []
    for i in range(FRAMES):
        t = i / FRAMES
        world = floor.copy()
        pen = ImageDraw.Draw(world)
        for reach, angle, beat in monsters:
            bob = 5 * math.sin(4 * math.pi * t + beat)
            x = middle[0] + math.cos(angle) * reach * 480 + math.cos(angle) * bob
            y = middle[1] + math.sin(angle) * reach * 275 + math.sin(angle) * bob
            pen.ellipse((x - 25, y + 6, x + 25, y + 25), fill=(8, 8, 10))
            pen.ellipse((x - 19, y - 26, x + 19, y + 18), fill=(60, 24, 28), outline=(176, 54, 52), width=3)
            pen.ellipse((x - 11, y - 14, x - 3, y - 6), fill=(255, 100, 64))
            pen.ellipse((x + 3, y - 14, x + 11, y - 6), fill=(255, 100, 64))
        x, y = middle
        pen.ellipse((x - 27, y + 8, x + 27, y + 27), fill=(8, 8, 10))
        pen.ellipse((x - 36, y - 4, x + 36, y + 34), outline=BLUE, width=4)
        pen.ellipse((x - 19, y - 32, x + 19, y + 18), fill=(196, 204, 220), outline=(245, 247, 252), width=2)
        out = ease(t, .16, .46) - ease(t, .84, .99)
        zoom = LIMIT[0] + (LIMIT[1] - LIMIT[0]) * out
        w, h = SCREEN[0] * zoom, SCREEN[1] * zoom
        frame = world.resize(SCREEN, Image.LANCZOS, (x - w / 2, y - h / 2, x + w / 2, y + h / 2))
        if out > .02:
            layer = Image.new("RGBA", SCREEN)
            pen = ImageDraw.Draw(layer)
            a, b = SCREEN[0] / 2 * (1 - 1 / zoom), SCREEN[1] / 2 * (1 - 1 / zoom)
            tint = AMBER + (round(230 * min(1, out * 2)),)
            for start in np.arange(a, SCREEN[0] - a - 6, 20):
                for level in (b, SCREEN[1] - b):
                    pen.line((start, level, min(start + 11, SCREEN[0] - a), level), fill=tint, width=2)
            for start in np.arange(b, SCREEN[1] - b - 6, 20):
                for side in (a, SCREEN[0] - a):
                    pen.line((side, start, side, min(start + 11, SCREEN[1] - b)), fill=tint, width=2)
            pen.text((a + 12, b + 10), "Game limit", font=font(20), fill=tint)
            pen.text((20, 16), "With Vastior", font=font(20), fill=INK + (round(255 * out),))
            frame.alpha_composite(layer)
        frames.append(frame)
    return frames


def card(name, demo, wanted):
    """Puts the demo on the card's screen, once for wide pages and once for phones."""
    for tag, layout, screen in (("", (850, 270), (398, 23, 826, 247)), ("-phone", (520, 584), (26, 309, 494, 554))):
        blank = render(name, layout, 2, bool(tag))
        x, y, right, bottom = (v * 2 for v in screen)
        size = right - x, bottom - y
        mask = rounded(size, 19)
        frames = []
        for i in wanted:
            frame = blank.copy()
            frame.paste(demo[i].resize(size, Image.LANCZOS).convert("RGB"), (x, y), mask)
            ImageDraw.Draw(frame).rounded_rectangle((x, y, right - 1, bottom - 1), 20, outline=(92, 96, 106), width=2)
            frames.append(frame)
        if len(frames) == 1:
            frames[0].save(f"{sys.argv[2]}-{name}{tag}.png")
            continue
        out = HERE.parent / f"{name}{tag}"
        frames[0].save(f"{out}.webp", save_all=True, append_images=frames[1:], duration=FRAME_MS, loop=0, quality=78, method=4, kmin=0, kmax=0)
        frames[47].save(f"{out}-still.webp", quality=90)


def main():
    still = sys.argv[1:2] == ["still"]
    for name, demo in (("pinsnip", pinsnip), ("vastior", vastior)):
        if still or name in sys.argv or len(sys.argv) == 1:
            card(name, demo(), [int(sys.argv[3])] if still else range(FRAMES))


if __name__ == "__main__":
    main()
