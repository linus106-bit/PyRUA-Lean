# Copyright 2026 PyRUA-Lean Contributors. Licensed under the Apache License, Version 2.0.
# Modified in the linus106-bit fork (2026-12): PanelCanvas, an on-screen button panel.
"""Full-bleed camera pixels for the 720p media track. Metadata travels only on SCTP."""

from __future__ import annotations

from dataclasses import dataclass
from math import isqrt

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SIZE = (1280, 720)


def _slots(count: int):
    # Use even seams for 4:2:0. Resize each full field of view, without crops or dead zones.
    if count == 3:
        return ((0, 0, 720, 720), (720, 0, 560, 360), (720, 360, 560, 360))
    cols = isqrt(count - 1) + 1
    rows = (count + cols - 1) // cols
    if cols > SIZE[0] // 2 or rows > SIZE[1] // 2:
        raise ValueError("too many cameras for the canvas")
    slots = []
    for row in range(rows):
        n = min(cols, count - row * cols)
        top = row * 360 // rows * 2
        bottom = (row + 1) * 360 // rows * 2
        for col in range(n):
            left = col * 640 // n * 2
            right = (col + 1) * 640 // n * 2
            slots.append((left, top, right - left, bottom - top))
    return tuple(slots)


@dataclass(frozen=True)
class Region:
    """One full camera rectangle. Coordinates are half-open."""

    x: int
    y: int
    width: int
    height: int
    rows: int
    cols: int

    def pixel(self, x: int, y: int) -> tuple[int, int] | None:
        if not (self.x <= x < self.x + self.width and self.y <= y < self.y + self.height):
            return None
        # Sample the centre of the displayed pixel, even for downscaled images.
        return (
            (2 * (y - self.y) + 1) * self.rows // (2 * self.height),
            (2 * (x - self.x) + 1) * self.cols // (2 * self.width),
        )

    def screen(self, row: int, col: int) -> tuple[int, int]:
        if not (0 <= row < self.rows and 0 <= col < self.cols):
            raise ValueError("pixel outside native image")
        return (
            self.x + (2 * col + 1) * self.width // (2 * self.cols),
            self.y + (2 * row + 1) * self.height // (2 * self.rows),
        )


def _image(data):
    if (
        isinstance(data, np.ndarray)
        and data.dtype == np.uint8
        and data.ndim == 3
        and data.shape[2] == 3
    ):
        data = Image.fromarray(data)
    if not isinstance(data, Image.Image) or data.mode != "RGB" or not min(data.size):
        raise ValueError("expected nonempty HWC uint8 RGB or PIL RGB")
    return data


def i420(frame: Image.Image) -> bytes:
    """BT.601 limited-range Y, then 2x2-averaged U and V. No JPEG round trip."""
    if frame.size != SIZE or frame.mode != "RGB":
        raise ValueError("expected 1280x720 RGB")
    matrix = (
        0.256788,
        0.504129,
        0.097906,
        16,
        -0.148223,
        -0.290993,
        0.439216,
        128,
        0.439216,
        -0.367788,
        -0.071427,
        128,
    )
    y, u, v = frame.convert("RGB", matrix).split()
    return b"".join(
        (y.tobytes(), *(p.resize((640, 360), Image.Resampling.BOX).tobytes() for p in (u, v)))
    )


class HudCanvas:
    """A single tiling shared by the prompt, frame renderer and click decoder."""

    def __init__(self, cameras):
        self.cameras = tuple(cameras)
        if not self.cameras or len(set(self.cameras)) != len(self.cameras):
            raise ValueError("expected distinct cameras")
        self.slots = dict(zip(self.cameras, _slots(len(self.cameras)), strict=True))
        self.regions: dict[str, Region] = {}

    def camera_pixel(self, x, y) -> tuple[str, int, int]:
        if not all(
            type(v) in (int, float) and 0 <= v < n for v, n in zip((x, y), SIZE, strict=True)
        ):
            raise ValueError("expected absolute x,y in the 720p image")
        for camera, region in self.regions.items():
            rc = region.pixel(int(x), int(y))
            if rc is not None:
                return camera, *rc
        raise ValueError("no displayed observation")

    def render(self, images) -> Image.Image:
        canvas = Image.new("RGB", SIZE)
        regions = {}
        for camera, (x, y, w, h) in self.slots.items():
            source = _image(images[camera])
            regions[camera] = Region(x, y, w, h, source.height, source.width)
            if source.size != (w, h):
                source = source.resize((w, h), Image.Resampling.BILINEAR)
            canvas.paste(source, (x, y))
        self.regions = regions
        return canvas


PANEL_TOP = 480


@dataclass(frozen=True)
class Button:
    """One panel button. ``key`` is the keyboard shortcut it stands for; ``rect`` is half-open."""

    name: str
    key: str
    rect: tuple[int, int, int, int]
    text: tuple[str, ...]
    arrow: str = ""


def _cell(col, row, cols=1):
    return (4 + 106 * col, 484 + 78 * row, 106 * cols - 6, 72)


BUTTONS = (
    Button("BIG LEFT", "4", _cell(0, 1), ("10 cm",), "left"),
    Button("BIG RIGHT", "6", _cell(2, 1), ("10 cm",), "right"),
    Button("BIG TOP", "8", _cell(1, 0), ("10 cm",), "up"),
    Button("BIG BOTTOM", "2", _cell(1, 2), ("10 cm",), "down"),
    Button("SMALL LEFT", "left", _cell(3, 1), ("2 cm",), "left"),
    Button("SMALL RIGHT", "right", _cell(5, 1), ("2 cm",), "right"),
    Button("SMALL TOP", "up", _cell(4, 0), ("2 cm",), "up"),
    Button("SMALL BOTTOM", "down", _cell(4, 2), ("2 cm",), "down"),
    Button("RAISE 10", "9", _cell(6, 0), ("RAISE", "10 cm")),
    Button("LOWER 10", "3", _cell(6, 2), ("LOWER", "10 cm")),
    Button("RAISE 1", "pageup", _cell(7, 0), ("RAISE", "1 cm")),
    Button("LOWER 1", "pagedown", _cell(7, 2), ("LOWER", "1 cm")),
    Button("TURN +15", "[", _cell(8, 0), ("TURN", "+15 deg")),
    Button("TURN -15", "]", _cell(9, 0), ("TURN", "-15 deg")),
    Button("OPEN", "e", _cell(10, 0, 2), ("OPEN GRIPPER",)),
    Button("CLOSE", "d", _cell(10, 1, 2), ("CLOSE GRIPPER",)),
    Button("HOME", "h", _cell(10, 2, 2), ("HOME",)),
)
_LABELS = (
    (_cell(1, 1), ("MOVE", "BIG")),
    (_cell(4, 1), ("MOVE", "SMALL")),
    (_cell(6, 1, 2), ("HEIGHT",)),
)
_STATUS = _cell(8, 1, 2)[:2] + (206, 150)


def _centred(draw, rect, lines, font, fill):
    x, y, w, h = rect
    top = y + (h - 24 * len(lines)) / 2 + 12
    for i, line in enumerate(lines):
        draw.text((x + w / 2, top + 24 * i), line, font=font, fill=fill, anchor="mm")


def _arrow(draw, x, y, way, fill):
    dx, dy = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}[way]
    tip = (x + 15 * dx, y + 15 * dy)
    base = (x - 11 * dx, y - 11 * dy)
    draw.polygon(
        [tip, (base[0] + 14 * dy, base[1] + 14 * dx), (base[0] - 14 * dy, base[1] - 14 * dx)], fill=fill
    )


class PanelCanvas(HudCanvas):
    """Cameras in the upper two thirds, robot buttons below. Used by the click-only control mode."""

    def __init__(self, cameras):
        super().__init__(cameras)
        self.slots = {
            cam: (x, y * PANEL_TOP // SIZE[1], w, h * PANEL_TOP // SIZE[1])
            for cam, (x, y, w, h) in self.slots.items()
        }
        self.pressed = ""
        self.note = ""
        self._font = ImageFont.load_default(17)

    def button_at(self, x, y) -> Button | None:
        for button in BUTTONS:
            left, top, w, h = button.rect
            if left <= x < left + w and top <= y < top + h:
                return button
        return None

    def render(self, images) -> Image.Image:
        canvas = super().render(images)
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([0, PANEL_TOP, SIZE[0], SIZE[1]], fill=(24, 26, 32))
        for rect, lines in _LABELS:
            _centred(draw, rect, lines, self._font, (150, 156, 170))
        for button in BUTTONS:
            x, y, w, h = button.rect
            on = button.name == self.pressed
            draw.rounded_rectangle(
                [x, y, x + w - 1, y + h - 1],
                radius=10,
                fill=(222, 150, 40) if on else (58, 84, 130),
                outline=(200, 210, 230),
                width=2,
            )
            if button.arrow:
                _arrow(draw, x + w / 2, y + 26, button.arrow, (255, 255, 255))
                _centred(draw, (x, y + 40, w, h - 40), button.text, self._font, (255, 255, 255))
            else:
                _centred(draw, button.rect, button.text, self._font, (255, 255, 255))
        _centred(draw, _STATUS, ["LAST BUTTON", self.pressed or "-", self.note or "-"], self._font, (225, 228, 235))
        return canvas
