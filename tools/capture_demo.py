"""
Record the short animation of the README: the PPI of the escort jamming
scenario, 100 s of simulated time in about 10 s.

    python tools/capture_demo.py        # writes docs/assets/screens/demo.gif

Runs the real application off-screen with a fixed seed, like
capture_screenshots.py. Needs Pillow (the ``build`` extra has it).
"""

import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QBuffer, QSettings, QStandardPaths  # noqa: E402

_SANDBOX = tempfile.mkdtemp(prefix="radarsim-demo-")
QStandardPaths.setTestModeEnabled(True)
QSettings.setDefaultFormat(QSettings.Format.IniFormat)
QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, _SANDBOX)

from radarsim.io.scenario_loader import resolve_scenario  # noqa: E402
from radarsim.ui.main_window import MainWindow, ensure_application  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "assets" / "screens" / "demo.gif"
SCENARIO = "escort_jamming"
SIMULATED_SECONDS = 100.0
SPEED = 10.0
FRAME_EVERY_S = 1.25  # simulated time between frames
FRAME_MS = 125  # how long each is shown
WIDTH = 760


def main() -> int:
    from io import BytesIO

    from PIL import Image

    app = ensure_application()
    window = MainWindow(resolve_scenario(SCENARIO))
    window.resize(1280, 800)
    window.show()
    window.controller.call(lambda engine: setattr(engine, "seed", 3))
    window.controller.set_speed(SPEED)

    frames = []
    next_shot = 0.0
    deadline = time.time() + 180.0
    while time.time() < deadline:
        app.processEvents()
        time.sleep(0.004)
        frame = window.controller.latest
        if frame is None or frame.time < next_shot:
            continue
        next_shot += FRAME_EVERY_S
        buffer = QBuffer()
        buffer.open(QBuffer.OpenModeFlag.WriteOnly)
        window.stack.grab().save(buffer, "PNG")
        image = Image.open(BytesIO(bytes(buffer.data()))).convert("RGB")
        height = round(image.height * WIDTH / image.width)
        frames.append(image.resize((WIDTH, height), Image.LANCZOS))
        if frame.time >= SIMULATED_SECONDS:
            break
    window.close()
    app.processEvents()
    if len(frames) < 10:
        print("too few frames were captured", file=sys.stderr)
        return 1

    # One palette for the whole film keeps the colours steady and the file small.
    # It is taken from several frames side by side, so that colours which show
    # late (a track turning amber, the strobe) are in it.
    samples = frames[:: max(1, len(frames) // 6)]
    sheet = Image.new("RGB", (WIDTH * len(samples), frames[0].height))
    for index, sample in enumerate(samples):
        sheet.paste(sample, (index * WIDTH, 0))
    palette = sheet.quantize(colors=128, method=Image.MAXCOVERAGE)
    film = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    film[0].save(OUT, save_all=True, append_images=film[1:], duration=FRAME_MS, loop=0, optimize=True)
    print(f"wrote {OUT.name}: {len(film)} frames, {OUT.stat().st_size / 1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
