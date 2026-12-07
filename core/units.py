"""Table of unit conversions, used to check the constants the model writes into ``derive_column`` formulas.

The model writes a formula such as ``weight_kg * 2.20462`` from memory. ``verify_conversion`` works out which
conversion the request was about, evaluates the formula on test values, and either confirms it, replaces a
slightly wrong constant with the exact one, or leaves it alone when it cannot tell what was meant.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

from core.formula import evaluate_formula

# unit -> (category, scale to the category's base unit, offset). base = value * scale + offset
UNITS: Dict[str, Tuple[str, float, float]] = {
    # mass (base: kilogram)
    "kg": ("mass", 1.0, 0.0), "g": ("mass", 0.001, 0.0), "lb": ("mass", 0.45359237, 0.0), "oz": ("mass", 0.028349523125, 0.0),
    "stone": ("mass", 6.35029318, 0.0),
    # length (base: metre)
    "m": ("length", 1.0, 0.0), "cm": ("length", 0.01, 0.0), "mm": ("length", 0.001, 0.0), "km": ("length", 1000.0, 0.0),
    "in": ("length", 0.0254, 0.0), "ft": ("length", 0.3048, 0.0), "yd": ("length", 0.9144, 0.0), "mi": ("length", 1609.344, 0.0),
    # temperature (base: kelvin)
    "c": ("temperature", 1.0, 273.15), "f": ("temperature", 5.0 / 9.0, 255.3722222222222), "k": ("temperature", 1.0, 0.0),
    # volume (base: litre)
    "l": ("volume", 1.0, 0.0), "ml": ("volume", 0.001, 0.0), "gal": ("volume", 3.785411784, 0.0),
    "floz": ("volume", 0.0295735295625, 0.0),
    # time (base: second)
    "s": ("time", 1.0, 0.0), "min": ("time", 60.0, 0.0), "h": ("time", 3600.0, 0.0), "day": ("time", 86400.0, 0.0),
    # speed (base: metre per second)
    "mps": ("speed", 1.0, 0.0), "kph": ("speed", 1 / 3.6, 0.0), "mph": ("speed", 0.44704, 0.0),
    # area (base: square metre)
    "sqm": ("area", 1.0, 0.0), "sqft": ("area", 0.09290304, 0.0), "acre": ("area", 4046.8564224, 0.0),
    "hectare": ("area", 10000.0, 0.0),
}

# Words that name a unit. Short ambiguous ones (m, c, f, k, l, g, in, s, h) count only inside column names.
LONG_ALIASES: Dict[str, str] = {
    "kg": "kg", "kgs": "kg", "kilogram": "kg", "kilograms": "kg", "kilo": "kg", "kilos": "kg",
    "gram": "g", "grams": "g", "lb": "lb", "lbs": "lb", "pound": "lb", "pounds": "lb", "oz": "oz", "ounce": "oz",
    "ounces": "oz", "stone": "stone",
    "meter": "m", "meters": "m", "metre": "m", "metres": "m", "cm": "cm", "centimeter": "cm", "centimeters": "cm",
    "centimetre": "cm", "centimetres": "cm", "mm": "mm", "millimeter": "mm", "millimeters": "mm", "km": "km",
    "kilometer": "km", "kilometers": "km", "kilometre": "km", "kilometres": "km", "inch": "in", "inches": "in",
    "ft": "ft", "foot": "ft", "feet": "ft", "yd": "yd", "yard": "yd", "yards": "yd", "mi": "mi", "mile": "mi",
    "miles": "mi",
    "celsius": "c", "centigrade": "c", "fahrenheit": "f", "kelvin": "k",
    "liter": "l", "liters": "l", "litre": "l", "litres": "l", "ml": "ml", "milliliter": "ml", "milliliters": "ml",
    "gallon": "gal", "gallons": "gal", "gal": "gal",
    "second": "s", "seconds": "s", "minute": "min", "minutes": "min", "min": "min", "hour": "h", "hours": "h",
    "day": "day", "days": "day",
    "mph": "mph", "kph": "kph", "kmh": "kph", "mps": "mps",
    "sqm": "sqm", "sqft": "sqft", "acre": "acre", "acres": "acre", "hectare": "hectare", "hectares": "hectare",
}
SHORT_ALIASES: Dict[str, str] = {"m": "m", "c": "c", "f": "f", "k": "k", "l": "l", "g": "g", "in": "in", "s": "s",
                                 "h": "h", "hr": "h"}


def _tokens(text: str) -> List[str]:
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(text))  # heightCm -> height Cm
    return [t for t in re.split(r"[^a-z0-9]+", spaced.lower()) if t]


def find_units(text: str, allow_short: bool = False) -> List[str]:
    """Units named in ``text``, in order of first appearance."""
    found: List[str] = []
    for token in _tokens(text):
        unit = LONG_ALIASES.get(token) or (SHORT_ALIASES.get(token) if allow_short else None)
        if unit and unit not in found:
            found.append(unit)
    return found


def convert_value(x: float, src: str, dst: str) -> float:
    cat_s, scale_s, off_s = UNITS[src]
    cat_d, scale_d, off_d = UNITS[dst]
    if cat_s != cat_d:
        raise ValueError(f"cannot convert {src} to {dst}")
    return ((x * scale_s + off_s) - off_d) / scale_d


def conversion_formula(column: str, src: str, dst: str) -> str:
    """Exact ``scale * x + offset`` for src -> dst, as a formula over a quoted column."""
    offset = convert_value(0.0, src, dst)
    scale = convert_value(1.0, src, dst) - offset
    text = f'"{column}" * {scale:.10g}'
    if abs(offset) > 1e-9:
        text += f" {'+' if offset > 0 else '-'} {abs(offset):.10g}"
    return text


def _candidates(request: str, new_column: str, source: str) -> List[Tuple[str, str]]:
    from_name = find_units(source, allow_short=True)
    to_hints = find_units(new_column, allow_short=True) + find_units(request)
    asked = [u for u in dict.fromkeys(to_hints)]
    pairs: List[Tuple[str, str]] = []
    for src in from_name or asked:
        for dst in asked:
            if src != dst and UNITS[src][0] == UNITS[dst][0] and (src, dst) not in pairs:
                pairs.append((src, dst))
    return pairs


def verify_conversion(expression: str, sources: Sequence[str], request: str,
                      new_column: str) -> Tuple[str, Optional[str]]:
    """Return ``(expression, note)``. The expression is replaced only when it is a near miss of a known
    conversion; ``note`` says what was checked (None when no conversion was recognised)."""
    if len(sources) != 1:
        return expression, None
    column = sources[0]
    probes = pd.DataFrame({column: [1.0, 37.0, 100.0]})
    try:
        got = evaluate_formula(probes, expression).astype(float).tolist()
    except Exception:
        return expression, None
    for src, dst in _candidates(request, new_column, column):
        want = [convert_value(x, src, dst) for x in probes[column]]
        if all(abs(g - w) <= 1e-4 * max(1.0, abs(w)) for g, w in zip(got, want)):
            return expression, f"Checked: {src} → {dst} matches the conversion table."
        near = all(abs(g - w) <= 0.15 * max(1.0, abs(w)) for g, w in zip(got, want))
        if near:
            fixed = conversion_formula(column, src, dst)
            return fixed, f"Corrected the {src} → {dst} constant using the conversion table."
    return expression, None
