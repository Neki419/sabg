from __future__ import annotations

from typing import TypeAlias

RGBColor: TypeAlias = tuple[int, int, int]


BLACK: RGBColor = (0, 0, 0)
WHITE: RGBColor = (255, 255, 255)
GRAY: RGBColor = (120, 120, 120)
DARK_GRAY: RGBColor = (28, 28, 28)

SEGMENTATION: RGBColor = (255, 0, 200)
ANALYSIS: RGBColor = (255, 220, 0)
BACKGROUND: RGBColor = (255, 120, 0)
BACKGROUND_UNAVAILABLE: RGBColor = (255, 40, 40)

TEXT: RGBColor = WHITE
TEXT_OUTLINE: RGBColor = BLACK