"""Geometry selection shared by batch, replica and transfer entry points."""


def geometry_mode(config, phase=None):
    mode = config.get("geometry_mode", "with_electrodes")
    if mode not in ("with_electrodes", "scattering_only"):
        raise ValueError(f"未知 geometry_mode: {mode!r}")
    if "SW_line" in config and not isinstance(config["SW_line"], bool):
        raise ValueError("SW_line 必须为 true/false")
    if uses_density_only_5775(config) and "SW_line" in config:
        if config["SW_line"] != (config["defect_layout"] == "equidistant"):
            raise ValueError("SW_line 与已解析的 defect_layout 不符，请从原始配置重新生成")
    if mode == "scattering_only":
        if config.get("structure_mode", "defects") != "defects":
            raise ValueError("scattering_only 只支持缺陷生成模式，不能与 assemble 组合")
        if phase not in (None, "lammps", "band_gap"):
            raise ValueError("geometry_mode=scattering_only 仅支持 --phase lammps 或 band_gap")
    elif phase == "band_gap":
        raise ValueError("--phase band_gap 需要 geometry_mode=scattering_only 的交付结构")
    return mode


def density_layout(structures, sw_line):
    """Only pure 5775 changes the default placement for density-only tubes."""
    return "random" if set(structures) == {"5775"} and not sw_line else "equidistant"


def uses_density_only_5775(config):
    return (config.get("structure_mode", "defects") == "defects"
            and config.get("defect_layout") in ("random", "equidistant")
            and set(config.get("structures", ())) == {"5775"})


def density_suffix(layout, target, scattering_only):
    """Keep existing scattering-only paths separate from electrode results."""
    if layout not in ("random", "equidistant"):
        return ""
    prefix = "" if scattering_only else "_electrodes"
    return f"{prefix}_{layout}_{target}"


def fixed_length_sw_line(config):
    """Automatic-length tubes already encode their placement in defect_layout."""
    return (config.get("structure_mode", "defects") == "defects"
            and config.get("defect_layout") is None
            and set(config.get("structures", ())) == {"5775"}
            and config.get("SW_line", False))
