"""Visual theme: tokens, fonts, icons and the application stylesheet."""

from pathlib import Path

from .tokens import DARK, LIGHT, MOTION, SPACE, TYPE, Palette, affiliation_colour

ASSETS = Path(__file__).resolve().parent.parent / "assets"

_current: Palette = DARK


def palette() -> Palette:
    """The active palette."""
    return _current


def set_palette(value: Palette) -> None:
    global _current
    _current = value


def scope_palette() -> Palette:
    """
    Colours of whatever is drawn on a scope. The scopes are dark in both
    themes, as a display in a dim room is, so this is always the dark palette.
    """
    return DARK


__all__ = [
    "ASSETS",
    "DARK",
    "LIGHT",
    "MOTION",
    "SPACE",
    "TYPE",
    "Palette",
    "affiliation_colour",
    "palette",
    "scope_palette",
    "set_palette",
]
