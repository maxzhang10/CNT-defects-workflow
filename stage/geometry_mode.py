"""Geometry selection shared by batch, replica and transfer entry points."""

SW_LAYOUTS = ("random", "line", "z_uniform")
DENSITY_LAYOUTS = ("random", "equidistant", "z_uniform")


def read_sw_layout(config, default="random"):
    """Resolve a single configuration level before applying template defaults."""
    if "SW_line" in config:
        if not isinstance(config["SW_line"], bool):
            raise ValueError("SW_line 必须为 true/false")
        default = "line" if config["SW_line"] else "random"
        if "SW_layout" in config and config["SW_layout"] != default:
            raise ValueError("同一配置中的 SW_layout 与 SW_line 冲突，请只保留 SW_layout")
    layout = config.get("SW_layout", default)
    if layout not in SW_LAYOUTS:
        raise ValueError(f"SW_layout 必须为 random、line 或 z_uniform，当前值: {layout!r}")
    return layout


def sw_layout(config, default="random"):
    """Effective placement of pure 5775 anchors, including old saved replicas."""
    if (config.get("structure_mode", "defects") != "defects"
            or set(config.get("structures", config.get("type_list", ()))) != {"5775"}):
        return "random"
    stored = config.get("defect_layout")
    if stored in DENSITY_LAYOUTS:
        default = "line" if stored == "equidistant" else stored
    return read_sw_layout(config, default)


def sw_layout_fields(layout, density_only=False):
    """Retain the legacy boolean only where it unambiguously describes placement."""
    if layout == "z_uniform":
        return {"SW_layout": layout}
    if layout == "line" or density_only:
        return {"SW_line": layout == "line"}
    return {}


def geometry_mode(config, phase=None):
    mode = config.get("geometry_mode", "with_electrodes")
    if mode not in ("with_electrodes", "scattering_only"):
        raise ValueError(f"未知 geometry_mode: {mode!r}")
    if "SW_line" in config or "SW_layout" in config:
        layout = read_sw_layout(config)
        if uses_density_only_5775(config) and density_layout(config["structures"], layout) != config["defect_layout"]:
            raise ValueError("SW_layout / SW_line 与已解析的 defect_layout 不符，请从原始配置重新生成")
    if mode == "scattering_only":
        if config.get("structure_mode", "defects") != "defects":
            raise ValueError("scattering_only 只支持缺陷生成模式，不能与 assemble 组合")
        if phase not in (None, "lammps", "band_gap"):
            raise ValueError("geometry_mode=scattering_only 仅支持 --phase lammps 或 band_gap")
    elif phase == "band_gap":
        raise ValueError("--phase band_gap 需要 geometry_mode=scattering_only 的交付结构")
    return mode


def density_layout(structures, layout):
    if isinstance(layout, bool):
        layout = "line" if layout else "random"
    if set(structures) != {"5775"} or layout == "line":
        return "equidistant"
    return layout


def uses_density_only_5775(config):
    return (config.get("structure_mode", "defects") == "defects"
            and config.get("defect_layout") in DENSITY_LAYOUTS
            and set(config.get("structures", ())) == {"5775"})


def density_suffix(layout, target, scattering_only):
    """Keep existing scattering-only paths separate from electrode results."""
    if layout not in DENSITY_LAYOUTS:
        return ""
    prefix = "" if scattering_only else "_electrodes"
    return f"{prefix}_{layout}_{target}"
