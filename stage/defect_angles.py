"""Validation of defect anchor azimuths and Stone–Wales orientations."""
import math


def normalize_sw_direct(value):
    if value not in ("random", "ax", "he"):
        raise ValueError(f"SW_direct 必须为 random、ax 或 he，当前值: {value!r}")
    return value


def sw_direction(config):
    mode = normalize_sw_direct(config.get("SW_direct", "random"))
    if config.get("structure_mode") == "assemble" or "5775" not in config.get("structures", ()):
        return "random"
    return mode


def sw_tag(mode, line=False, *, layout=None):
    if layout is None:
        layout = "line" if line else "random"
    direction = "" if mode == "random" else f"_SW_{mode}"
    return direction if layout == "random" else f"{direction}_{layout}"


def format_defect_record(item):
    """Use the same initial geometry in new and resumed replica logs."""
    line = (
        f"  #{item['no']:02d} type={item['type']:>4s}, "
        f"index={item['index_when_created']:5d}, "
        f"theta={item['theta']: .6f}, z={item['z']: .6f}"
    )
    if "sw_orientation" in item:
        line += (f", sw_orientation={item['sw_orientation']}, "
                 f"rotated_angle_deg={item['rotated_angle_deg']:.6f}")
    return line


def normalize_angle_range(value):
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(isinstance(x, bool) or not isinstance(x, (int, float))
                   or not math.isfinite(x) for x in value)):
        raise ValueError("defect_angle_range_deg must contain two finite numbers")
    start, end = map(float, value)
    width = end - start
    if not 0 < width <= 360:
        raise ValueError("defect_angle_range_deg requires 0 < end - start <= 360")
    if width == 360:
        return [0.0, 360.0]
    start %= 360
    return [start, start + width]
