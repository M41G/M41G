"""Renders the README pictures. Needs Pillow, numpy and Edge: python source/build.py"""
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).parent
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
FRAMES, FRAME_MS = 24, 80
STAR = (1215, 165)  # pixel in still.webp, same spot as the website


def render(panel, size, scale, narrow=False):
    """One panel of profile.html as a transparent picture."""
    with tempfile.TemporaryDirectory() as folder:
        shot = Path(folder) / "shot.png"
        url = (HERE / "profile.html").resolve().as_uri() + ("?narrow" if narrow else "") + f"#{panel}"
        # Edge refuses windows narrower than about 500 px, so phone panels are laid out at 520.
        subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--allow-file-access-from-files",
                        "--default-background-color=00000000", f"--force-device-scale-factor={scale}",
                        f"--window-size={size[0]},{size[1]}", "--virtual-time-budget=2000",
                        f"--screenshot={shot}", url], check=True, capture_output=True, timeout=60)
        return Image.open(shot).convert("RGBA").copy()


def shade(size, narrow):
    """Darkens the side of the photo the words sit on."""
    x, y = np.meshgrid(np.linspace(0, 1, size[0]), np.linspace(0, 1, size[1]))
    dark = np.clip((y - .54) / .26, 0, 1) if narrow else np.clip((.62 - x) / .5, 0, 1) * np.clip((y - .3) / .5, 0, 1) * .8
    alpha = Image.fromarray((dark * 255).astype(np.uint8))
    layer = Image.new("RGBA", size, (10, 10, 10, 255))
    layer.putalpha(alpha)
    return layer


def star(size, at, glow):
    x, y = np.meshgrid(np.arange(size[0]) - at[0], np.arange(size[1]) - at[1])
    core = np.exp(-(x**2 + y**2) / 7)
    halo = .28 * np.exp(-(x**2 + y**2) / 130)
    rays = .75 * (np.exp(-np.abs(y) / 9 - x**2 / .8) + np.exp(-np.abs(x) / 9 - y**2 / .8))
    alpha = np.clip((core + halo + rays) * glow, 0, 1)
    layer = Image.new("RGBA", size, (199, 220, 255, 255))
    layer.putalpha(Image.fromarray((alpha * 255).astype(np.uint8)))
    return layer


def hero(name, crop, size, layout, narrow):
    """The rainy street. Every drop falls a whole number of times per loop, so it repeats without a jump."""
    zoom = size[0] / (crop[2] - crop[0])
    photo = Image.open(HERE / "still.webp").convert("RGBA").crop(crop)
    street = Image.new("RGBA", size, (10, 10, 10, 255))
    street.paste(photo.resize((size[0], round(photo.height * zoom)), Image.LANCZOS))
    street.alpha_composite(shade(size, narrow))
    words = render("hero", layout, size[0] / layout[0], narrow).resize(size, Image.LANCZOS)
    star_at = ((STAR[0] - crop[0]) * zoom, (STAR[1] - crop[1]) * zoom)

    rng = np.random.default_rng(7)
    drops = [(rng.uniform(0, size[0]), rng.uniform(0, 1), rng.integers(1, 4), rng.uniform(.4, 1)) for _ in range(size[0] // 7)]
    span = size[1] + 80
    frames = []
    for i in range(FRAMES):
        frame = street.copy()
        rain = Image.new("RGBA", size)
        pen = ImageDraw.Draw(rain)
        for x, start, falls, near in drops:
            y = (start + falls * i / FRAMES) % 1 * span - 60
            pen.line((x, y, x - 1, y + 16 + 14 * falls * near), fill=(225, 230, 238, int(70 * near)))
        frame.alpha_composite(rain)
        frame.alpha_composite(star(size, star_at, .8 + .2 * math.sin(2 * math.pi * i / FRAMES)))
        frame.alpha_composite(words)
        frames.append(frame.convert("RGB"))
    out = HERE.parent
    frames[0].save(out / f"{name}.webp", save_all=True, append_images=frames[1:], duration=FRAME_MS, loop=0, quality=72, method=4, kmin=0, kmax=0)
    frames[0].save(out / f"{name}-still.webp", quality=85)


def main():
    hero("street", (0, 45, 1672, 881), (1200, 600), (850, 425), False)
    hero("street-phone", (800, 30, 1672, 941), (800, 1000), (520, 650), True)
    for panel, wide, phone in (("projects", 160, 170), ("pinsnip", 180, 262), ("vastior", 180, 240)):
        render(panel, (850, wide), 2).convert("RGB").save(HERE.parent / f"{panel}.webp", lossless=True)
        render(panel, (520, phone), 2, True).convert("RGB").save(HERE.parent / f"{panel}-phone.webp", lossless=True)


if __name__ == "__main__":
    main()
