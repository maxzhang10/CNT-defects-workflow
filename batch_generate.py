#!/usr/bin/env python3
"""
批量运行 CNT 缺陷 LAMMPS + DPNEGF 工作流。

职责收敛为一句话：batch.json → 每个物理配置展开 N 个 replica 的
workflow_config.json + 并发调度 run_multi.py。

配置只来自 --config 指定的 batch.json（默认 ./batch.json），
格式与校验规则见 stage/batch_config.py 的模块 docstring。
CLI 只保留纯运行时开关（scheduler / max-parallel / skip-conductance），
物理参数（replica 数、seed、温度等）一律写在 JSON 中，避免双重真相。
并发上限 max_parallel 随批次经常调整，也可写在批配置顶层作为默认
（CLI --max-parallel 显式指定时优先）；它是运行时参数，不进
template / configs，不参与 provenance hash。

确定性约定：seed = base_seed + config 内的 replica 序号（按
config × temperature 块独立计数，不跨 config 全局递增）。因此：
- 同一物理目录的 seed 永远只由 replica 序号决定；
- 调大任意 config 的 replicas 只追加新 replica，不影响其他任何
  已有 replica 的 seed 与结果（P0-4 校验通过）。
"""

import argparse
import copy
import importlib
import json
import hashlib
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent
_STAGE_DIR = _REPO_ROOT / "stage"
for _p in (_REPO_ROOT, _STAGE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import batch_config as bc
import cnt_geometry
import negf_provenance
from defect_angles import sw_direction, sw_tag
from geometry_mode import (DENSITY_LAYOUTS, density_suffix, read_sw_layout, sw_layout,
                           sw_layout_fields, uses_density_only_5775)


class ProgressRecorder:
    """
    记录每个物理配置的 replica 任务进度，追加写入 record.log。

    每行格式：
        [时间] 配置相对路径: 完成数/总数 (当前 task_id OK/FAIL)

    计数按 task_id 去重，任务无论 OK/FAIL 都计入"已完成"，
    表示该 replica 的 workflow 已经跑完一轮、不会再被本批次重试。
    """

    def __init__(self, log_path, total_by_config):
        self._log_path = log_path
        self._total_by_config = total_by_config
        self._done_by_config = {
            config: set() for config in total_by_config
        }
        self._lock = threading.Lock()

    def record(self, config_name, task_id, status):
        with self._lock:
            done = self._done_by_config[config_name]
            done.add(task_id)
            total = self._total_by_config[config_name]
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            line = (
                f"[{timestamp}] {config_name}: "
                f"{len(done)}/{total} done "
                f"({task_id} {status})\n"
            )
            with self._log_path.open("a", encoding="utf-8") as f:
                f.write(line)


def make_folder_name(structures, l_def, density, uc_sha256=None, SW_direct="random", SW_line=False,
                     SW_layout=None):
    """
    生成与 ele_multi_defects_ele.py 完全一致的目录名。

    示例：
        5775_L008_0.1016A-1
    """
    if not structures:
        raise ValueError("structures 不能为空")

    type_name = "_".join(
        str(item)
        for item in structures
    )

    name = (
        f"{type_name}{sw_tag(SW_direct, SW_line, layout=SW_layout)}"
        f"_L{int(l_def):03d}"
        f"_{float(density):.4f}A-1"
    )
    return name + (f"_UC{uc_sha256[:12]}" if uc_sha256 else "")


def build_tasks(batch, base_root):
    """
    将每个物理配置展开为各自 replicas 条独立 LAMMPS 轨迹。

    同一物理配置的 replica：
    - 使用独立的缺陷结构 seed（每个 replica 缺陷位置不同）；
    - 使用独立的 lammps_seed（每个 replica 热运动轨迹不同）；
    - 写入同一配置目录下相互独立的 replica_XXX 子目录。

    每个 config 必须显式声明自己的 replicas（batch_config 校验保证），
    实现"不同长度配不同 replica 数"，且不存在全局默认值的歧义。
    """
    if batch.get("structure_mode") == "assemble":
        return build_assemble_tasks(batch, base_root)
    template = batch["template"]
    tasks = []
    used_roots = {}

    # seed 索引按 (config, temperature) 块内独立计数，不全局递增。
    # 这样调大列表靠前 config 的 replicas，不会平移靠后 config 的 seed；
    # 同一物理目录的 seed 永远只由 replica 序号决定。
    # 副作用：不同 config 之间 seed 数值会重复（如都是 base+1..base+N），
    # 但 seed 只驱动各自几何上的缺陷采样，不构成全局身份，无影响。
    block_index = 0
    prev_block_key = None

    for cfg in batch["configs"]:
        # 能量网格（energy_grid）完全沿用 input.json 模板默认值，
        # 不再从配置读取 espacing/negf_energy_window。
        for temperature in batch["temperatures"]:
            m = cfg["m"]
            n = cfg["n"]
            l_def = cfg["l_def"]
            buffer_pl = (
                cfg["buffer_pl"]
                if cfg.get("buffer_pl") is not None
                else template.get("buffer_pl")
            )
            release_uc = (
                cfg["release_uc"]
                if cfg.get("release_uc") is not None
                else template.get("release_uc")
            )
            # ele_T 可选：None 表示沿用 DPNEGF input.json 模板值
            ele_T = (
                cfg["ele_T"]
                if cfg.get("ele_T") is not None
                else template.get("ele_T")
            )
            defect_count_mode = cfg.get("defect_count_mode", "same_count")
            structures = cfg["structures"]
            settings = {**template, **cfg}
            direction = sw_direction(settings)
            placement = sw_layout(cfg, read_sw_layout(template))
            replicas = cfg["replicas"]

            # 必须使用与结构生成脚本相同的 geo_info，
            # 确保这里算出的密度和目录名完全一致。
            T, N_uc, l_PL, length = cnt_geometry.geo_info(
                m,
                n,
                float(template["r_max"]),
                l_def,
                buffer_pl,
                cfg.get("uc_file"),
                cfg.get("uc_sha256"),
            )

            actual_length = l_def * T
            if batch.get("geometry_mode") == "scattering_only":
                length = l_def
            target_density = (cfg.get("_resolution") or {}).get("defect_density")

            if defect_count_mode == "balanced_count":
                if target_density is None:
                    raise ValueError(
                        "balanced_count 必须与 defect_density 一起使用"
                    )
                expected_defects = target_density * actual_length
                ensemble_total_defects = bc.balanced_total_defects(
                    expected_defects, replicas
                )
                ensemble_actual_density = (
                    ensemble_total_defects / (replicas * actual_length)
                )
                # balanced_count 的 configuration 代表目标密度；各 replica
                # 的实际 N_defects/密度在下方展开时单独记录。
                configuration_density = target_density
            else:
                n_defects_same = cfg["N_defects"]
                expected_defects = float(n_defects_same)
                ensemble_total_defects = n_defects_same * replicas
                ensemble_actual_density = n_defects_same / actual_length
                # 保持旧目录规则：same_count 使用取整后的实际密度。
                configuration_density = ensemble_actual_density

            folder_name = make_folder_name(
                structures=structures,
                l_def=l_def,
                density=configuration_density,
                uc_sha256=cfg.get("uc_sha256"),
                SW_direct=direction,
                SW_layout="random" if cfg.get("defect_layout") else placement,
            )
            folder_name += density_suffix(cfg.get("defect_layout"), target_density,
                                          batch.get("geometry_mode") == "scattering_only")

            # 每个 replica 使用独立的缺陷结构 seed，
            # 实现缺陷位置的随机采样。
            block_key = (id(cfg), temperature)
            if block_key != prev_block_key:
                block_index = 0
                prev_block_key = block_key
            for replica in range(1, replicas + 1):
                block_index += 1
                if defect_count_mode == "balanced_count":
                    n_defects = bc.balanced_defect_count(
                        expected_defects, replica
                    )
                else:
                    n_defects = n_defects_same
                actual_density = n_defects / actual_length
                # structure_seed: 控制缺陷位置和类型，每个 replica 独立
                structure_seed = batch["base_structure_seed"] + block_index
                # lammps_seed: 控制 LAMMPS 热运动轨迹，每个 replica 独立
                lammps_seed = batch["base_lammps_seed"] + block_index

                # 目录层级：
                # data_root/温度/手性/缺陷配置/replica_XXX
                # 每个 replica 内部拥有独立的 lammps、dpnegf 和 flag。
                configuration_root = (
                    base_root
                    / f"{int(temperature)}K"
                    / f"{m}_{n}"
                    / folder_name
                )

                run_root = (
                    configuration_root
                    / f"replica_{replica:03d}"
                )

                task_id = (
                    f"{int(temperature)}K_"
                    f"{m}_{n}_"
                    f"{folder_name}_"
                    f"rep{replica:03d}"
                )

                # record.log 里按此名称聚合 replica 进度
                config_name = (
                    f"{int(temperature)}K/"
                    f"{m}_{n}/"
                    f"{folder_name}"
                )

                root_key = str(run_root.resolve())

                if root_key in used_roots:
                    previous_task = used_roots[root_key]

                    raise ValueError(
                        "检测到两个任务对应同一个目录：\n"
                        f"  任务1: {previous_task}\n"
                        f"  任务2: {task_id}\n"
                        f"  目录:  {run_root}\n"
                        "请检查 l_def、N_defects、structures 和 replica。"
                    )

                used_roots[root_key] = task_id

                tasks.append({
                    "task_id": task_id,
                    "config_name": config_name,
                    "temperature": int(temperature),
                    "m": m,
                    "n": n,
                    "l_def": l_def,
                    "buffer_pl": buffer_pl,
                    "defect_angle_range_deg": cfg.get("defect_angle_range_deg", template.get("defect_angle_range_deg", [0, 360])),
                    "release_uc": release_uc,
                    "ele_T": ele_T,
                    "e_fermi": cfg.get("e_fermi", template.get("e_fermi")),
                    "N_defects": n_defects,
                    "uc_file": cfg.get("uc_file"),
                    "uc_sha256": cfg.get("uc_sha256"),
                    "defect_count_mode": defect_count_mode,
                    "target_defect_density": target_density,
                    "defect_layout": cfg.get("defect_layout"),
                    "expected_defects_per_replica": expected_defects,
                    "actual_density": actual_density,
                    "ensemble_total_defects": ensemble_total_defects,
                    "ensemble_actual_density": ensemble_actual_density,
                    "structures": structures,
                    "SW_direct": direction,
                    "SW_layout": placement,
                    **sw_layout_fields(placement, density_only=True),
                    "density": configuration_density,
                    "folder_name": folder_name,
                    "replica": replica,
                    "replicas": replicas,
                    "data_root": base_root,
                    "configuration_root": configuration_root,
                    "run_root": run_root,
                    "T": float(T),
                    "N_uc": int(N_uc),
                    "l_PL": int(l_PL),
                    "length": int(length),
                    "seed": structure_seed,
                    "lammps_seed": lammps_seed,
                    "save_self_energy": cfg.get(
                        "save_self_energy", template["save_self_energy"]
                    ),
                    # 按手性解析自能缓存路径（per-config 覆盖优先，
                    # 否则用 template），实现不同手性使用不同的
                    # self_energy 文件。
                    "self_energy_cache": bc.resolve_self_energy_cache(
                        cfg["self_energy_cache"]
                        if cfg["self_energy_cache"] is not None
                        else template["self_energy_cache"],
                        m=m,
                        n=n,
                        data_root=base_root,
                        uc_sha256=cfg.get("uc_sha256"),
                        ele_T=ele_T,
                    ),
                    "conductance_mode": bc.conductance_mode_for_chirality(m, n),
                })

    return tasks


def build_assemble_tasks(batch, base_root):
    """Expand assembly configurations through the existing task scheduler."""
    import assemble
    tasks = []
    used_roots = set()
    template = batch["template"]
    for cfg in batch["configs"]:
        physical = {key: cfg[key] for key in (
            "modules", "defect_counts", "scatter_uc_count",
            "layout", "rotation_angles_deg", "module_sequence")}
        for key in ("defect_mix_mode", "total_defects", "_resolution", "defect_count_mode"):
            if key in cfg:
                physical[key] = cfg[key]
        resolution = cfg.get("_resolution", {})
        target_density = resolution.get("defect_density")
        count_label = f"D{sum(cfg['defect_counts'].values())}"
        if target_density is not None:
            count_label = f"rho{target_density:g}"
        fingerprint = hashlib.sha256(json.dumps(physical, sort_keys=True).encode()).hexdigest()[:12]
        for temperature in batch["temperatures"]:
            name = f"assemble_UC{cfg['scatter_uc_count']}_{count_label}_{fingerprint}"
            configuration_root = base_root / f"{temperature}K" / f"{cfg['m']}_{cfg['n']}" / name
            for replica in range(1, cfg["replicas"] + 1):
                replica_cfg = dict(cfg, defect_counts=bc.assemble_replica_counts(cfg, replica))
                if resolution:
                    # Ensemble size is recorded outside the per-structure provenance hash.
                    replica_cfg.pop("replicas")
                seed = batch["base_structure_seed"] + replica
                seeds = assemble.derive_seeds(
                    batch["base_structure_seed"], cfg["scatter_uc_count"], replica)
                sequence, actual = assemble.plan(replica_cfg, seed, placement_seed=seeds["placement_seed"])
                run_root = configuration_root / f"replica_{replica:03d}"
                if run_root in used_roots:
                    raise ValueError(f"two assembly tasks target the same directory: {run_root}")
                used_roots.add(run_root)
                count = sum(replica_cfg["defect_counts"].values())
                ele_T = cfg["ele_T"] if cfg["ele_T"] is not None else template.get("ele_T")
                task = {
                    "task_id": f"{temperature}K_{cfg['m']}_{cfg['n']}_{name}_rep{replica:03d}",
                    "config_name": f"{temperature}K/{cfg['m']}_{cfg['n']}/{name}",
                    "temperature": temperature, "m": cfg["m"], "n": cfg["n"],
                    "assembly": replica_cfg, "sequence": sequence,
                    "N_defects": count, "actual_density": count / actual,
                    "density": target_density if cfg.get("defect_count_mode") == "balanced_count" else count / actual,
                    "folder_name": name,
                    "replica": replica, "replicas": cfg["replicas"],
                    "data_root": base_root, "configuration_root": configuration_root,
                    "run_root": run_root, "seed": seed, **seeds,
                    "lammps_seed": batch["base_lammps_seed"] + replica,
                    "ele_T": ele_T,
                    "e_fermi": cfg.get("e_fermi", template.get("e_fermi")),
                    "save_self_energy": template["save_self_energy"],
                    "self_energy_cache": bc.resolve_self_energy_cache(
                        cfg["self_energy_cache"] if cfg["self_energy_cache"] is not None else template["self_energy_cache"],
                        m=cfg["m"], n=cfg["n"], data_root=base_root,
                        uc_sha256=cfg["modules"]["perfect"]["sha256"], ele_T=ele_T),
                    "conductance_mode": bc.conductance_mode_for_chirality(cfg["m"], cfg["n"]),
                }
                tasks.append(task)
    return tasks


def make_task_config(task, batch):
    """
    创建当前 replica 的独立配置。

    data_root 保留整个批次的数据根目录；
    structure_root 和 run_multi.py 的 --root 都指向具体 replica 目录。
    """
    if batch.get("structure_mode") == "assemble":
        return make_assemble_task_config(task, batch)
    config = copy.deepcopy(batch["template"])
    # Omit the default so existing random replicas can resume unchanged.
    config.pop("SW_direct", None)
    config.pop("SW_line", None)
    config.pop("SW_layout", None)
    if task.get("SW_direct", "random") != "random":
        config["SW_direct"] = task["SW_direct"]
    if set(task["structures"]) == {"5775"}:
        config.update(sw_layout_fields(sw_layout(task), bool(task.get("defect_layout"))))

    # 缺省模式沿用旧配置格式，历史 replica 可以继续断点续跑。
    if batch.get("geometry_mode") == "scattering_only":
        config["geometry_mode"] = "scattering_only"
    if task.get("defect_layout") in DENSITY_LAYOUTS:
        config["defect_layout"] = task["defect_layout"]
        config["target_defect_density_A_inv"] = task["target_defect_density"]

    # conductance_options.mu 只写入字符串标签（非数值）：
    #   fermi          -> ["Ef"]      （以费米能级为化学势）
    #   band_edge_bias -> ["Ev", "Ec"]（以带边为化学势）
    # Ec/Ev 由 DPNEGF 计算，Ef 可由 e_fermi 指定；实际使用值随结果输出，
    # 由收集器按标签从结果文件读取。
    mu_labels = (
        ["Ev", "Ec"]
        if task["conductance_mode"] == "band_edge_bias"
        else ["Ef"]
    )

    config.update({
        "lammps_device": batch.get("lammps_device", "gpu"),
        "lammps_mode": batch["lammps_mode"],
        "temperature": task["temperature"],
        "chirality": [
            task["m"],
            task["n"],
        ],
        "l_def": task["l_def"],
        "buffer_pl": task["buffer_pl"],
        "defect_angle_range_deg": task.get("defect_angle_range_deg", [0, 360]),
        "release_uc": task["release_uc"],
        "N_defects": task["N_defects"],
        "defect_count_mode": task["defect_count_mode"],
        "expected_defects_per_replica": task["expected_defects_per_replica"],
        "actual_density_A_inv": task["actual_density"],
        "ensemble_total_defects": task["ensemble_total_defects"],
        "ensemble_actual_density_A_inv": task["ensemble_actual_density"],
        "structures": task["structures"],
        "data_root": str(task["data_root"]),
        "structure_root": str(task["run_root"]),
        "seed": task["seed"],
        "lammps_seed": task["lammps_seed"],
        "lammps_replica": task["replica"],
        "lammps_repeats": task["replicas"],
        "density_A_inv": task["density"],
        "configuration_root": str(task["configuration_root"]),
        "md_sampling": {"n_samples": 1},
        "save_self_energy": task["save_self_energy"],
        # 覆盖 template 的自能缓存为按手性解析后的路径（None 表示沿用）。
        "self_energy_cache": task["self_energy_cache"],
        "conductance_mode": task["conductance_mode"],
        "e_fermi": task.get("e_fermi"),
        "conductance_options": {
            "mu": mu_labels,
        },
    })

    if task["uc_file"] is not None:
        config["uc_file"] = task["uc_file"]
        config["uc_sha256"] = task["uc_sha256"]

    if (
        task["defect_count_mode"] == "balanced_count"
        and task["target_defect_density"] is not None
    ):
        config["target_defect_density_A_inv"] = float(
            task["target_defect_density"]
        )

    # ele_T 仅在显式设置时写入 config：None 表示沿用 DPNEGF input.json
    # 模板值。
    if task["ele_T"] is not None:
        config["ele_T"] = float(task["ele_T"])

    return config


def make_assemble_task_config(task, batch):
    config = copy.deepcopy(batch["template"])
    cfg = task["assembly"]
    mu = ["Ev", "Ec"] if task["conductance_mode"] == "band_edge_bias" else ["Ef"]
    config.update({
        "structure_mode": "assemble", "assembly": copy.deepcopy(cfg),
        "seed_scheme": task["seed_scheme"],
        "placement_seed": task["placement_seed"], "rotation_seed": task["rotation_seed"],
        "lammps_device": batch.get("lammps_device", "gpu"),
        "lammps_mode": batch["lammps_mode"], "temperature": task["temperature"],
        "chirality": [task["m"], task["n"]], "l_def": 1,
        "buffer_pl": cfg["buffer_pl"],
        "N_defects": task["N_defects"], "structures": list(cfg["defect_counts"]),
        "data_root": str(task["data_root"]), "structure_root": str(task["run_root"]),
        "configuration_root": str(task["configuration_root"]),
        "seed": task["seed"], "lammps_seed": task["lammps_seed"],
        "lammps_replica": task["replica"], "lammps_repeats": task["replicas"],
        "density_A_inv": task["density"], "actual_density_A_inv": task["actual_density"],
        "save_self_energy": task["save_self_energy"],
        "self_energy_cache": task["self_energy_cache"],
        "conductance_mode": task["conductance_mode"],
        "e_fermi": task.get("e_fermi"),
        "conductance_options": {"mu": mu}, "md_sampling": {"n_samples": 1},
    })
    resolution = cfg.get("_resolution", {})
    config["defect_count_mode"] = cfg.get("defect_count_mode", "same_count")
    if "length_angstrom" in resolution:
        config["target_length_angstrom"] = resolution["length_angstrom"]
    if "defect_density" in resolution:
        expected = cfg["expected_defects_per_replica"]
        replicas = task["replicas"]
        total = (bc.balanced_total_defects(expected, replicas)
                 if cfg["defect_count_mode"] == "balanced_count" else replicas * task["N_defects"])
        length = cfg["scatter_uc_count"] * cfg["modules"]["perfect"]["length_angstrom"]
        config.update(target_defect_density_A_inv=resolution["defect_density"],
                      expected_defects_per_replica=expected, ensemble_total_defects=total,
                      ensemble_actual_density_A_inv=total / (replicas * length))
    if task["ele_T"] is not None:
        config["ele_T"] = float(task["ele_T"])
    return config


def check_provenance(run_root, new_hash):
    """
    P0-4：在覆盖 workflow_config.json 之前，先校验目录中已有完成结果
    的 provenance。只有旧结果的 provenance hash 与当前 config hash 完全
    一致才允许复用；不一致或无法确认时 fail-safe 报错，禁止覆盖旧配置
    并禁止复用旧结果。
    """
    if not run_root.is_dir():
        return

    mismatches = []
    checked = 0
    for done_flag in sorted(run_root.rglob("dpnegf_done.flag")):
        leaf = done_flag.parent
        checked += 1
        result = negf_provenance.result_file_path(leaf)
        saved_hash = negf_provenance.read_hash_file(
            negf_provenance.provenance_hash_path(leaf)
        )
        if not result.is_file() or result.stat().st_size == 0:
            mismatches.append(
                f"{leaf}: done flag 存在但结果文件缺失或为空 ({result})"
            )
        elif saved_hash is None:
            mismatches.append(
                f"{leaf}: 旧结果缺少 provenance hash，无法确认配置一致性"
            )
        elif saved_hash != new_hash:
            mismatches.append(
                f"{leaf}: 配置已变更 (provenance={saved_hash[:12]}... "
                f"!= 当前={new_hash[:12]}...)"
            )
    if mismatches:
        details = "\n".join(f"  - {m}" for m in mismatches)
        raise RuntimeError(
            f"检测到 {checked} 个已完成 DPNEGF 结果与新配置不一致，"
            f"禁止覆盖旧配置或复用旧结果 (P0-4):\n{details}\n"
            "请使用新目录运行，或删除对应 dpnegf_done.flag 与 output/ "
            "后显式重新计算。"
        )


def matches_saved_config(saved, config):
    # Older resolved workflows encoded SW_line=True only via their layout.
    if uses_density_only_5775(saved) and saved["defect_layout"] == "equidistant":
        saved = {"SW_line": True, **saved}
    return saved == config


def run_single_task(
    task,
    batch,
    scheduler,
    workflow_dir,
    phase="all",
):
    task_id = task["task_id"]
    run_root = task["run_root"]

    config = make_task_config(task, batch)

    config_path = None
    start = time.time()

    try:
        if phase in ("lammps", "all") and (run_root / "lammps/data.lmp").exists() and not (run_root / "workflow_config.json").exists():
            raise ValueError(f"Existing LAMMPS inputs have no saved configuration: {run_root}")
        if phase in ("lammps", "all") and (run_root / "workflow_config.json").exists():
            saved = json.loads((run_root / "workflow_config.json").read_text(encoding="utf-8"))
            if not matches_saved_config(saved, config):
                raise ValueError(f"Existing LAMMPS configuration changed: {run_root}")
        if phase == "all" and batch.get("structure_mode") == "assemble" and run_root.exists() and any(run_root.iterdir()):
            raise FileExistsError(f"assembly output already exists; refusing to overwrite: {run_root}")
        new_hash = negf_provenance.compute_negf_config_hash(config)
        check_provenance(run_root, new_hash)

        # 提前创建独立根目录。
        # 之后 ele_multi_defects_ele.py 会在其中生成 lammps/。
        run_root.mkdir(
            parents=True,
            exist_ok=True,
        )

        # 永久保存实际运行配置。
        permanent_config = (
            run_root
            / "workflow_config.json"
        )

        with permanent_config.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                config,
                file,
                indent=2,
                ensure_ascii=False,
            )

        # 每个任务使用唯一临时配置文件，
        # 避免多个 run_multi.py 并发读取同一个 config。
        # 临时文件必须写到 run_root（JuiceFS 数据分区）而非默认 /tmp：
        # /tmp 在登录节点根分区上，大批量并发时会把根分区写满
        # （Errno 28 No space left on device）。
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".json",
            prefix=f"cnt_{task_id}_",
            dir=run_root,
            delete=False,
            encoding="utf-8",
        ) as file:
            json.dump(
                config,
                file,
                indent=2,
                ensure_ascii=False,
            )

            config_path = Path(file.name)

        cmd = [
            sys.executable,
            str(workflow_dir / "run_multi.py"),
            "--config",
            str(config_path),
            "--root",
            str(run_root),
            "--scheduler",
            scheduler,
            # 批量模式下不在每个 replica 内单独收集；
            # 等全部 workflow 成功后统一跨 replica 汇总。
            "--skip-conductance",
            "--phase", phase,
        ]

        print(
            f"[START] {task_id}  "
            f"density={task['density']:.4f}A^-1  "
            f"replica={task['replica']}/{task['replicas']}",
            flush=True,
        )

        # 隔离 run_multi.py 的详细输出：每个 replica 的完整内部日志
        # （含全部 INFO 与 traceback）写入其自身目录的 workflow.log，
        # 不再混入 batch 主日志，便于失败时排查。
        # 以写入模式打开，覆盖已有同名 workflow.log（无需显式删除）。
        workflow_log = run_root / "workflow.log"
        with workflow_log.open(
            "w",
            encoding="utf-8",
        ) as log_file:
            result = subprocess.run(
                cmd,
                cwd=workflow_dir,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )

        elapsed = time.time() - start

        status = (
            "OK"
            if result.returncode == 0
            else "FAIL"
        )

        print(
            f"[{status}] {task_id} "
            f"exit={result.returncode}, "
            f"elapsed={elapsed / 60:.1f} min",
            flush=True,
        )

        if result.returncode != 0:
            print(
                f"[FAIL] {task_id}\n"
                f"        dir        = {run_root.resolve()}\n"
                f"        exit       = {result.returncode}\n"
                f"        detail_log = {workflow_log.resolve()}\n"
                f"        (目录已保留，未自动清理或重试)",
                flush=True,
            )

        return (
            task_id,
            result.returncode,
            status,
        )

    except Exception as exc:
        elapsed = time.time() - start

        print(
            f"[FAIL] {task_id}\n"
            f"        dir   = {run_root.resolve()}\n"
            f"        error = {type(exc).__name__}: {exc}\n"
            f"        (目录已保留，未自动清理或重试)",
            file=sys.stderr,
            flush=True,
        )
        # 注意：此处异常发生在 subprocess.run 之前（目录已建/未建），
        # run_multi.py 未启动，没有 workflow.log 可指。

        return (
            task_id,
            1,
            "FAIL",
        )

    finally:
        if config_path is not None:
            config_path.unlink(
                missing_ok=True
            )


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "并行运行不同长度的 "
            "LAMMPS + DPNEGF 工作流"
        )
    )

    parser.add_argument(
        "--config",
        default=None,
        help=(
            "批配置文件路径（batch.py 或 batch.json，格式见 "
            "stage/batch_config.py 的模块 docstring）。"
            "缺省依次探测 ./batch.py、./batch.json。"
        ),
    )

    parser.add_argument(
        "--scheduler",
        choices=[
            "local",
            "slurm",
            "pool",
        ],
        default="slurm",
    )

    parser.add_argument(
        "--max-parallel",
        type=int,
        default=None,
        help=(
            "同时运行的独立 workflow 数上限。"
            "缺省用批配置里的 max_parallel（未配置则为 16）。"
        ),
    )

    parser.add_argument("--para", type=int, default=None,
                        help="pool 模式的目标 GPU 数；每张卡对应一个 Slurm array worker")
    parser.add_argument("--worker-time", default="08:00:00",
                        help="pool 模式每个单卡 worker 的 Slurm 时限")
    parser.add_argument("--pool-partition", default=None,
                        help="pool 模式的 GPU 分区；不指定时使用集群默认分区")
    parser.add_argument("--pool-cpus", type=int, default=6,
                        help="pool 模式每张 GPU 配套的 CPU 核数")
    parser.add_argument("--pool-mem", default=None,
                        help="pool 模式每个 worker 的内存，例如 32G")
    parser.add_argument("--pool-setup", default=None,
                        help="计算节点上执行的 Bash 环境初始化脚本")
    parser.add_argument("--pool-status", action="store_true",
                        help="查看当前 data_root 的 GPU 资源池进度")
    parser.add_argument("--pool-wait", action="store_true",
                        help="提交后等待 LAMMPS 资源池计算及结构交付结束（manage 使用）")
    parser.add_argument("--pool-retry-failed", action="store_true",
                        help="重新领取已失败任务；需先按现有恢复流程处理 leaf 失败标记")

    parser.add_argument(
        "--workflow-dir",
        default=str(_REPO_ROOT),
        help=(
            "工作流代码目录，默认使用 batch_generate.py 所在目录。"
            "这样从 workflow_2 运行时会自动使用 workflow_2/run_multi.py "
            "及 workflow_2/stage，而不会误调用其他工作流副本。"
        ),
    )

    parser.add_argument(
        "--skip-conductance",
        action="store_true",
        help="跳过批次结束后的跨 replica 电导汇总。",
    )

    parser.add_argument('--phase', choices=('all', 'lammps', 'dpnegf', 'band_gap'), default='all')
    args = parser.parse_args()

    if args.max_parallel is not None and args.max_parallel < 1:
        raise ValueError("--max-parallel 必须大于 0")

    return args


def main():
    args = parse_args()

    workflow_dir = Path(
        args.workflow_dir
    ).resolve()

    config_arg = args.config
    if config_arg is None:
        for candidate in ("batch.py", "batch.json"):
            if Path(candidate).is_file():
                config_arg = candidate
                break
        else:
            raise FileNotFoundError(
                "未指定 --config，且当前目录下找不到 batch.py / batch.json"
            )
    print(f"[INFO] 批配置文件: {Path(config_arg).resolve()}")

    if args.phase == "band_gap":
        from band_gap import run_batch
        from cluster_inputs import validate_templates
        if args.scheduler == "pool" or args.pool_status:
            raise ValueError("CPU band_gap 支持 slurm 或 local 调度")
        runtime = bc.load_runtime_config(config_arg, electrode_overrides=False)
        templates = validate_templates(runtime["lammps_device"], "band_gap", workflow_dir)
        return run_batch(runtime["data_root"], templates, args.scheduler,
                         args.max_parallel or runtime["max_parallel"] or 16)

    if args.scheduler == "pool" or args.pool_status:
        import gpu_pool
        if args.pool_status:
            gpu_pool.status(bc.load_runtime_config(config_arg)["data_root"])
            return 0
        if args.phase == "lammps":
            args.skip_conductance = True
        if args.para is None or args.para < 1 or args.pool_cpus < 1:
            raise ValueError("pool 模式要求 --para 和 --pool-cpus 均大于 0")
        if args.pool_setup and not Path(args.pool_setup).is_file():
            raise FileNotFoundError(args.pool_setup)
        batch = (bc.load_runtime_config(config_arg) if args.phase == "dpnegf"
                 else bc.load(config_arg))
        bc.geometry_mode(batch, args.phase)
        if batch["lammps_device"] != "gpu":
            raise ValueError("pool 模式需要 lammps_device='gpu'")
        if batch.get("structure_mode") == "assemble":
            raise ValueError("pool 模式目前不支持 assemble 的失败恢复；请使用现有 slurm 模式")
        base_root = batch["data_root"]
        tasks = (gpu_pool.imported_tasks(batch, workflow_dir) if args.phase == "dpnegf"
                 else build_tasks(batch, base_root))
        rc = gpu_pool.submit(args, batch, tasks, workflow_dir, config_arg)
        if rc == 0 and args.pool_wait:
            return gpu_pool.wait(base_root)
        return rc

    if args.phase == "dpnegf":
        from split_workflow import run_imported_batch
        runtime = bc.load_runtime_config(config_arg)
        bc.geometry_mode(runtime, args.phase)
        if args.max_parallel is None:
            args.max_parallel = runtime['max_parallel'] or 16
        return run_imported_batch(args, workflow_dir, runtime['data_root'], runtime['lammps_device'],
                                  runtime['dpnegf_overrides'])

    batch = bc.load(config_arg)
    bc.geometry_mode(batch, args.phase)
    base_root = batch["data_root"]
    if args.phase == "lammps":
        args.skip_conductance = True
    if batch.get("structure_mode") == "assemble":
        base_root.mkdir(parents=True, exist_ok=True)

    # Plan B 解析表：纯手写 l_def/N_defects 的批次为 None，不打印。
    resolution_table = bc.format_resolution_table(batch["configs"])
    if resolution_table:
        print(resolution_table)

    # 并发上限：CLI 显式指定优先，其次批配置 max_parallel，默认 16。
    # 是运行时参数，不影响任何 replica 的 seed / provenance。
    max_parallel = (
        args.max_parallel
        if args.max_parallel is not None
        else (batch["max_parallel"] or 16)
    )

    run_multi_path = (
        workflow_dir
        / "run_multi.py"
    )

    if not run_multi_path.is_file():
        raise FileNotFoundError(
            f"找不到 {run_multi_path}"
        )

    collect_script = (
        workflow_dir
        / "stage"
        / "collect_md_conductance.py"
    )

    if not args.skip_conductance and not collect_script.is_file():
        raise FileNotFoundError(
            f"找不到跨 replica 电导收集脚本: {collect_script}"
        )

    tasks = build_tasks(
        batch=batch,
        base_root=base_root,
    )

    if not tasks:
        print("[INFO] 没有需要运行的任务")
        return 0

    published = set()
    if args.phase == "lammps" and (base_root / "transfer_manifest.json").exists():
        from split_workflow import load_manifest
        # A also contains unfinished replica directories; B retains the strict check.
        manifest = load_manifest(base_root, check_replica_directories=False)
        by_root = {task['run_root'].resolve(): task for task in tasks}
        for entry in manifest['replicas']:
            run = (base_root / entry['replica']).resolve()
            if run not in by_root:
                raise ValueError(f"Published replica is absent from this batch: {run}; use a new data_root")
            saved = json.loads((run / 'workflow_config.json').read_text(encoding='utf-8'))
            if not matches_saved_config(saved, make_task_config(by_root[run], batch)):
                raise ValueError(f"Published LAMMPS configuration changed: {run}; use a new data_root")
            published.add(by_root[run]['task_id'])

    max_workers = min(
        max_parallel,
        len(tasks),
    )

    print("=" * 70)
    print(f"[INFO] 总任务数: {len(tasks)}  "
          f"并发: {max_workers} (上限 {max_parallel})  "
          f"scheduler: {args.scheduler}")
    print(f"[INFO] data_root: {base_root}")
    print("=" * 70)

    all_results = {}
    start = time.time()

    # 每个物理配置的 replica 总数，用于 record.log 进度计数
    total_by_config = {}
    for task in tasks:
        total_by_config[task["config_name"]] = (
            total_by_config.get(task["config_name"], 0) + 1
        )

    record_log = base_root / "record.log"
    recorder = ProgressRecorder(record_log, total_by_config)
    with record_log.open("a", encoding="utf-8") as f:
        f.write(
            f"\n===== batch start {time.strftime('%Y-%m-%d %H:%M:%S')} "
            f"({len(tasks)} tasks, "
            f"{len(total_by_config)} configurations) =====\n"
        )
        # Plan B 解析表随批次启动段存档，事后可追溯当时的取整结果
        if resolution_table:
            f.write(resolution_table + "\n")

    print(f"[INFO] record.log: {record_log}")

    # Do not rewrite/reconvert files that may already be in use on B.
    for task in tasks:
        if task['task_id'] in published:
            all_results[task['task_id']] = (task['task_id'], 0)
            recorder.record(task['config_name'], task['task_id'], 'REUSED')
    if published:
        print(f"[INFO] Reusing {len(published)} published replicas", flush=True)

    # 每个 task 都有独立 run_root，并发执行所有任务。
    # 单个任务失败不中断整个批次：保留其目录文件，记录失败信息，
    # 由调用方事后检查并决定是否手动重跑。
    with ThreadPoolExecutor(
        max_workers=max_workers
    ) as executor:
        future_to_task = {
            executor.submit(
                run_single_task,
                task,
                batch,
                args.scheduler,
                workflow_dir,
                args.phase,
            ): task
            for task in tasks
            if task['task_id'] not in published
        }

        for future in as_completed(
            future_to_task
        ):
            task = future_to_task[future]
            task_id = task["task_id"]

            try:
                result = future.result()
                returncode = result[1]
                status = result[2]
                if returncode == 0 and args.phase == "lammps":
                    from split_workflow import export_manifest
                    export_manifest(base_root, [task])
            except Exception as exc:
                print(
                    f"[ERROR] 未捕获异常 "
                    f"{task_id}: "
                    f"{type(exc).__name__}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                returncode = 1
                status = "FAIL"

            recorder.record(
                task["config_name"],
                task_id,
                status,
            )

            all_results[task_id] = (task_id, returncode)

    # 转换结果为列表格式
    all_results_list = list(all_results.values())

    failed = [
        task_id
        for task_id, returncode in all_results_list
        if returncode != 0
    ]

    elapsed = time.time() - start

    print("\n" + "=" * 70)

    print(
        f"成功: "
        f"{len(all_results_list) - len(failed)}"
        f"/{len(all_results_list)}"
    )

    print(
        f"失败: {len(failed)}"
    )

    print(
        f"总耗时: "
        f"{elapsed / 60:.1f} min"
    )

    # 批次结束时在 record.log 写一行每个配置的最终进度汇总
    with record_log.open("a", encoding="utf-8") as f:
        f.write(
            f"----- batch end {time.strftime('%Y-%m-%d %H:%M:%S')} "
            f"(success {len(all_results_list) - len(failed)}"
            f"/{len(all_results_list)}) -----\n"
        )
        for config_name in sorted(total_by_config):
            done = len(recorder._done_by_config[config_name])
            f.write(
                f"  {config_name}: "
                f"{done}/{total_by_config[config_name]} done\n"
            )

    if failed:
        print("失败任务：")

        for task_id in failed:
            task = next(
                t for t in tasks
                if t["task_id"] == task_id
            )
            print(
                f"  {task_id}\n"
                f"    -> {task['run_root'].resolve()}"
            )

        return 1

    if not args.skip_conductance:
        print("\n" + "=" * 70)
        print("[INFO] 全部 workflow 成功，开始跨 replica 汇总电导")

        collect_cmd = [
            sys.executable,
            str(collect_script),
            "--root",
            str(base_root),
            # 每个 config 可有自己的 replica 数，不再传全局
            # --expected-replicas；由各 configuration 目录内的
            # workflow_config.json 自报 lammps_repeats。
        ]

        # 只汇总本次 batch 展开的物理配置，避免把 data_root 下
        # 其他历史配置或测试目录混入本次总表。
        configuration_roots = sorted(
            {
                Path(task["configuration_root"]).resolve()
                for task in tasks
            }
        )
        for configuration_root in configuration_roots:
            collect_cmd.extend(
                ["--configuration-dir", str(configuration_root)]
            )
            matching_tasks = [
                task for task in tasks
                if Path(task["configuration_root"]).resolve() == configuration_root
            ]
            first_task = matching_tasks[0]
            if any(
                task["conductance_mode"] != first_task["conductance_mode"]
                or task["temperature"] != first_task["temperature"]
                for task in matching_tasks
            ):
                raise ValueError(
                    f"configuration {configuration_root} has inconsistent "
                    "conductance_mode/temperature task settings"
                )
            collect_cmd.extend(
                [
                    "--configuration-settings",
                    json.dumps(
                        {
                            "configuration_dir": str(configuration_root),
                            "temperature": first_task["temperature"],
                            "conductance_mode": first_task["conductance_mode"],
                        }
                    ),
                ]
            )

        collect_result = subprocess.run(
            collect_cmd,
            cwd=workflow_dir,
            text=True,
            check=False,
        )

        if collect_result.returncode != 0:
            print(
                f"[FAIL] 电导汇总失败，exit={collect_result.returncode}",
                file=sys.stderr,
                flush=True,
            )
            return collect_result.returncode

        print("[OK] 电导汇总完成", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
