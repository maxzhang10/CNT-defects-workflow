"""Deterministic random streams for directly generated CNT defects."""

import hashlib
import json


SEED_SCHEME = "random-v2"
LEGACY = "legacy"
PURPOSES = ("placement", "defect_type", "orientation", "azimuth")
STREAM_KEYS = tuple(f"{purpose}_seed" for purpose in PURPOSES)
SEED_KEYS = ("seed_scheme", "base_structure_seed", "seed", *STREAM_KEYS)


def derive_seeds(base_seed, m, n, l_def, n_defects, structures, replica=0, *,
                 target_density=None):
    """Hash resolved dimensions and the ordered choice list (including weights)."""
    if type(base_seed) is not int or base_seed < 0 or type(replica) is not int or replica < 0:
        raise ValueError("base_structure_seed 和 replica 必须为非负整数")
    identity = [SEED_SCHEME, base_seed, m, n, l_def, n_defects, list(structures),
                replica, None if target_density is None else float(target_density)]
    seeds = {"seed_scheme": SEED_SCHEME, "base_structure_seed": base_seed}
    for purpose in PURPOSES:
        payload = json.dumps([*identity, purpose], separators=(",", ":"), allow_nan=False)
        seeds[f"{purpose}_seed"] = int.from_bytes(
            hashlib.sha256(payload.encode("ascii")).digest(), "big")
    # Existing consumers display 'seed' as the structure/placement seed.
    seeds["seed"] = seeds["placement_seed"]
    return seeds


def _ensemble_density(source):
    # Fixed-length same_count is physically identical to an explicit count.
    # Balanced and auto-sized ensembles also have a distinct density identity.
    if source.get("defect_layout") or source.get("defect_count_mode") == "balanced_count":
        return source.get("target_defect_density", source.get("target_defect_density_A_inv"))
    return None


def task_seeds(task, base_seed, scheme, *, legacy_index=None):
    if scheme == LEGACY:
        return {"seed": base_seed + (task["replica"] if legacy_index is None else legacy_index)}
    if scheme != SEED_SCHEME:
        raise ValueError(f"Unknown direct seed_scheme: {scheme!r}")
    return derive_seeds(
        base_seed, task["m"], task["n"], task["l_def"], task["N_defects"],
        task["structures"], task["replica"], target_density=_ensemble_density(task),
    )


def seed_fields(source):
    """Legacy workflow configs and defects.json must keep their original keys."""
    if source.get("seed_scheme") == SEED_SCHEME:
        return {key: source[key] for key in SEED_KEYS}
    return {"seed": int(source.get("seed", 20260705))}


def resolve_config(config):
    """Resolve an explicit standalone v2 request or verify a batch's recorded seeds."""
    if config.get("structure_mode") == "assemble":
        return config
    scheme = config.get("seed_scheme", LEGACY)
    if scheme == LEGACY:
        if any(key in config for key in STREAM_KEYS):
            raise ValueError("派生种子缺少匹配的 seed_scheme=random-v2")
        return config
    if scheme != SEED_SCHEME:
        raise ValueError(f"Unknown direct seed_scheme: {scheme!r}")
    replica = config.get("lammps_replica", config.get("replica", 0))
    seeds = derive_seeds(
        config.get("base_structure_seed"), *config["chirality"], config["l_def"],
        config["N_defects"], config["structures"], replica,
        target_density=_ensemble_density(config),
    )
    for key, value in seeds.items():
        if key in config and config[key] != value:
            raise ValueError(f"{key} 与 {scheme} 派生值不符，请核对配置")
    return {**config, **seeds}


def check_resume(config, saved):
    """Never relabel an existing direct geometry with a different stream."""
    if config.get("structure_mode") == "assemble":
        return
    if saved.get("seed_scheme", LEGACY) != config.get("seed_scheme", LEGACY):
        raise ValueError("已有结构的 seed_scheme 不符，请使用原方案或新目录")
    if config.get("seed_scheme") == SEED_SCHEME:
        for key in SEED_KEYS:
            if saved.get(key) != config[key]:
                raise ValueError(f"已有结构的 {key} 与 random-v2 配置不符")
    elif "seed" in saved and saved["seed"] != int(config.get("seed", 20260705)):
        raise ValueError("已有结构的 seed 与 legacy 配置不符")
