"""Turns the panels of profile.html into pictures, for hero.py and cards.py. Needs Pillow and Edge."""
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

HERE = Path(__file__).parent
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"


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
