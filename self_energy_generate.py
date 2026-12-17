#!/usr/bin/env python3

import argparse
import copy
import importlib
import json
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


CHIRAL_CONFIGS = [
    {
        "m": 5,
        "n": 5,
        "uc_file": "/public5/home/t6s008517/dpnegf/uc_self_energy_flow/input_files/uc_POSCAR/5_5/POSCAR",
        "buffer_pl": 2,
        "l_def": 3,
        "N_defects": 0,
        "structures": ["MVH"],
        "replicas": 1,
    }
]



TEMPERATURES = [300]


# 每个物理配置独立运行的 LAMMPS 轨迹数。
# 可由命令行 --lammps-repeats 覆盖。
DEFAULT_LAMMPS_REPEATS =1

# 直接生成与 batch_generate 共用种子方案，旧任务可改为 "legacy"。
SEED_SCHEME = "random-v2"
BASE_STRUCTURE_SEED = 20260705
BASE_LAMMPS_SEED = 23456789


TEMPLATE  = {
    "r_max": 6.5,
    "md_steps": 0,
    "lammps_device": "gpu",  # "cpu": CH.airebo-m / "gpu": *.pth
    "release_uc": 0,
    "data_root": ("/public5/home/t6s008517/dpnegf/uc_opt_self_energy_culculate/5_5/"),
        
    # defect_density 接口可选 same_count / balanced_count；下方显式
    # N_defects 配置始终使用 same_count。
    "defect_count_mode": "balanced_count",
    "ele_T": 300,
    "save_self_energy": False,
    # 相对路径按每个 DPNEGF leaf 解析，各 replica 使用自己的缓存。
    # 若改成跨 replica 共享的绝对路径，外部 UC 要加入
    # {uc_sha256} 和 {ele_T}，并考虑模型、r_max 等电子参数。
    "self_energy_cache": {
        "use_saved": False,
        "save_path": "./self_energy/",
    },
    "md_sampling": {"n_samples": 1},
}

def load_cnt_geometry(workflow_dir):
    """
    从 workflow/stage 目录导入 cnt_geometry。

    batch 脚本可以放在 workflow 根目录，
    不要求当前工作目录正好是 stage。
    """
    stage_dir = workflow_dir / "stage"
    module_path = stage_dir / "cnt_geometry.py"

    if not module_path.is_file():
        raise FileNotFoundError(
            f"找不到 cnt_geometry.py: {module_path}"
        )

    stage_dir_text = str(stage_dir)

    if stage_dir_text not in sys.path:
        sys.path.insert(0, stage_dir_text)

    return importlib.import_module("cnt_geometry")


def make_folder_name(
    structures,
    l_def,
    density,
    uc_sha256=None,
    sw_suffix="",
):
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
        f"{type_name}{sw_suffix}"
        f"_L{int(l_def):03d}"
        f"_{float(density):.4f}A-1"
    )
    return name + (f"_UC{uc_sha256[:12]}" if uc_sha256 else "")


def build_tasks(
    base_root,
    cnt_geometry,
    lammps_repeats,
):
    """
    将每个物理配置展开为 lammps_repeats 条独立 LAMMPS 轨迹。

    同一物理配置的 replica：
    - 使用独立的缺陷结构 seed（每个 replica 缺陷位置不同）；
    - 使用独立的 lammps_seed（每个 replica 热运动轨迹不同）；
    - 写入同一配置目录下相互独立的 replica_XXX 子目录。
    """
    tasks = []
    used_roots = {}
    physical_index = 0
    task_index = 0

    # stage 目录已由 load_cnt_geometry 加入 sys.path。
    import batch_config as bc
    import random_seeds
    from defect_angles import sw_direction, sw_tag
    from geometry_mode import density_suffix, read_sw_layout, sw_layout, sw_layout_fields

    default_layout = read_sw_layout(TEMPLATE)
    for index, cfg in enumerate(CHIRAL_CONFIGS):
        layout = None
        auto_density = None
        if "defect_density" in cfg and "l_def" not in cfg and "length_angstrom" not in cfg:
            resolved = bc.validate_config_entry(
                dict(cfg, replicas=lammps_repeats), index, Path(__file__).resolve(),
                default_uc_file=TEMPLATE.get("uc_file"), default_sw_layout=default_layout,
            )
            layout = resolved["defect_layout"]
            auto_density = resolved["_resolution"]["defect_density"]
            cfg = dict(cfg, l_def=resolved["l_def"], N_defects=resolved["N_defects"],
                       defect_layout=layout, defect_count_mode="same_count")
            cfg.pop("defect_density")
        settings = {**TEMPLATE, **cfg}
        direction = sw_direction(settings)
        placement = sw_layout(cfg, default_layout)
        conductance_mode = bc.conductance_mode_for_chirality(cfg["m"], cfg["n"])
        save_self_energy = cfg.get(
            "save_self_energy", TEMPLATE["save_self_energy"]
        )
        if not isinstance(save_self_energy, bool):
            raise ValueError("save_self_energy must be a boolean")
        # 可选：按手性覆盖自能缓存路径，不同手性使用不同 self_energy 文件。
        # save_path 支持 {m} {n} {chirality} {data_root} 占位符。
        se_cache_raw = cfg.get("self_energy_cache", TEMPLATE["self_energy_cache"])
        se_cache_raw = bc._validate_self_energy_cache(
            se_cache_raw, "self_energy_cache", "CHIRAL_CONFIGS"
        )
        # 能量网格（energy_grid）完全沿用 input.json 模板默认值，
        # 不再从 cfg/TEMPLATE 读取 espacing/negf_energy_window。
        for temperature in TEMPERATURES:
            physical_index += 1

            m = int(cfg["m"])
            n = int(cfg["n"])
            uc_file = cfg.get("uc_file", TEMPLATE.get("uc_file"))
            uc_sha256 = None
            if uc_file is not None:
                from uc_source import read_poscar_metadata
                uc_file = uc_file.format(m=m, n=n, chirality=f"{m}_{n}")
                uc_path = Path(uc_file).expanduser()
                if not uc_path.is_absolute():
                    uc_path = Path(__file__).resolve().parent / uc_path
                uc_meta = read_poscar_metadata(uc_path)
                expected_atoms = cnt_geometry.calculate_atom_count(m, n, 1)
                if uc_meta["atom_count"] != expected_atoms:
                    raise ValueError(
                        f"外部 ({m},{n}) UC 原子数应为 {expected_atoms}: {uc_path}"
                    )
                uc_file = uc_meta["path"]
                uc_sha256 = uc_meta["sha256"]

            has_l_def = "l_def" in cfg
            has_target_length = "length_angstrom" in cfg
            if has_l_def == has_target_length:
                raise ValueError(
                    "CHIRAL_CONFIGS 中必须且只能设置 l_def 或 "
                    "length_angstrom"
                )
            if has_l_def:
                l_def = bc._require_int(
                    cfg["l_def"], "l_def", "CHIRAL_CONFIGS"
                )
            else:
                target_length = bc._require_positive_finite(
                    cfg["length_angstrom"],
                    "length_angstrom",
                    "CHIRAL_CONFIGS",
                )
                uc_length = (
                    uc_meta["length_angstrom"]
                    if uc_file is not None else bc.uc_length(m, n)
                )
                l_def = max(1, bc._round_positive(target_length / uc_length))

            has_n_defects = "N_defects" in cfg
            has_target_density = "defect_density" in cfg
            if has_n_defects == has_target_density:
                raise ValueError(
                    "CHIRAL_CONFIGS 中必须且只能设置 N_defects 或 "
                    "defect_density"
                )

            defect_count_mode = bc._require_defect_count_mode(
                cfg.get(
                    "defect_count_mode",
                    TEMPLATE.get("defect_count_mode", "same_count"),
                ),
                "defect_count_mode",
                "CHIRAL_CONFIGS",
            )
            target_density = None
            n_defects_same = None
            if has_n_defects:
                # 自能预生成保留 N_defects=0 的既有用法。
                n_defects_same = bc._require_int(
                    cfg["N_defects"],
                    "N_defects",
                    "CHIRAL_CONFIGS",
                    minimum=0,
                )
                defect_count_mode = "same_count"
            else:
                target_density = bc._require_positive_finite(
                    cfg["defect_density"],
                    "defect_density",
                    "CHIRAL_CONFIGS",
                )
            buffer_pl = cfg.get("buffer_pl", TEMPLATE.get("buffer_pl"))
            if buffer_pl is not None:
                buffer_pl = bc._require_int(
                    buffer_pl, "buffer_pl", "CHIRAL_CONFIGS", minimum=0
                )
            structures = list(cfg["structures"])
            # ele_T 可选：显式设置时覆写 DPNEGF input.json 的电极温度，
            # None 表示沿用模板值（与 batch_generate 语义一致）。
            ele_T = cfg.get("ele_T", TEMPLATE.get("ele_T"))
            if ele_T is not None:
                ele_T = bc._require_ele_T(
                    ele_T, "ele_T", "CHIRAL_CONFIGS"
                )
            se_cache = bc.resolve_self_energy_cache(
                se_cache_raw, m=m, n=n, data_root=base_root,
                uc_sha256=uc_sha256, ele_T=ele_T,
            )

            # 必须使用与结构生成脚本相同的 geo_info，
            # 确保这里算出的密度和目录名完全一致。
            T, N_uc, l_PL, length = cnt_geometry.geo_info(
                m,
                n,
                float(TEMPLATE["r_max"]),
                l_def,
                buffer_pl,
                uc_file,
                uc_sha256,
            )

            actual_length = l_def * T
            if target_density is not None:
                expected_defects = target_density * actual_length
                if defect_count_mode == "balanced_count":
                    ensemble_total_defects = bc.balanced_total_defects(
                        expected_defects, lammps_repeats
                    )
                    ensemble_actual_density = (
                        ensemble_total_defects
                        / (lammps_repeats * actual_length)
                    )
                    configuration_density = target_density
                else:
                    n_defects_same = max(
                        1, bc._round_positive(expected_defects)
                    )
                    ensemble_total_defects = n_defects_same * lammps_repeats
                    ensemble_actual_density = n_defects_same / actual_length
                    configuration_density = ensemble_actual_density
            else:
                expected_defects = float(n_defects_same)
                ensemble_total_defects = n_defects_same * lammps_repeats
                ensemble_actual_density = n_defects_same / actual_length
                configuration_density = ensemble_actual_density

            folder_name = make_folder_name(
                structures=structures,
                l_def=l_def,
                density=configuration_density,
                uc_sha256=uc_sha256,
                sw_suffix=sw_tag(direction, layout="random" if layout else placement),
            )
            folder_name += density_suffix(layout, auto_density, scattering_only=False)

            # 每个 replica 使用独立的缺陷结构 seed，
            # 实现缺陷位置的随机采样。
            for replica in range(1, lammps_repeats + 1):
                task_index += 1
                if defect_count_mode == "balanced_count":
                    n_defects = bc.balanced_defect_count(
                        expected_defects, replica
                    )
                else:
                    n_defects = n_defects_same
                actual_density = n_defects / actual_length
                # 旧脚本按全局任务序号编号，v2 与普通批入口按 replica 对齐。
                lammps_seed = BASE_LAMMPS_SEED + (
                    task_index if SEED_SCHEME == random_seeds.LEGACY else replica)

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

                task = {
                    "task_id": task_id,
                    "temperature": int(temperature),
                    "m": m,
                    "n": n,
                    "l_def": l_def,
                    "buffer_pl": buffer_pl,
                    "N_defects": n_defects,
                    "uc_file": uc_file,
                    "uc_sha256": uc_sha256,
                    "defect_count_mode": defect_count_mode,
                    "target_defect_density": auto_density if layout else target_density,
                    "defect_layout": layout,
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
                    "lammps_repeats": lammps_repeats,
                    "data_root": base_root,
                    "configuration_root": configuration_root,
                    "run_root": run_root,
                    "T": float(T),
                    "N_uc": int(N_uc),
                    "l_PL": int(l_PL),
                    "length": int(length),
                    "lammps_seed": lammps_seed,
                    "save_self_energy": save_self_energy,
                    "self_energy_cache": se_cache,
                    "conductance_mode": conductance_mode,
                    "ele_T": ele_T,
                }
                task.update(random_seeds.task_seeds(
                    task, BASE_STRUCTURE_SEED, SEED_SCHEME, legacy_index=task_index))
                tasks.append(task)

    return tasks


def make_task_config(task):
    """
    创建当前 replica 的独立配置。

    data_root 保留整个批次的数据根目录；
    structure_root 和 run_multi.py 的 --root 都指向具体 replica 目录。
    """
    import random_seeds
    from geometry_mode import sw_layout, sw_layout_fields

    config = copy.deepcopy(TEMPLATE)
    config.pop("SW_direct", None)
    config.pop("SW_line", None)
    config.pop("SW_layout", None)
    if task.get("defect_layout"):
        config["defect_layout"] = task["defect_layout"]
    if set(task["structures"]) == {"5775"}:
        config.update(sw_layout_fields(sw_layout(task), bool(task.get("defect_layout"))))
    if task.get("SW_direct", "random") != "random":
        config["SW_direct"] = task["SW_direct"]

    # conductance_options.mu 只写入字符串标签（非数值）：
    #   fermi          -> ["Ef"]
    #   band_edge_bias -> ["Ev", "Ec"]
    # Ec/Ev/Ef 的实际能量值由 DPNEGF 计算后随 negf.out.pth 输出，
    # 由收集器按标签从结果文件读取，不再由外部提供。
    mu_labels = (
        ["Ev", "Ec"]
        if task["conductance_mode"] == "band_edge_bias"
        else ["Ef"]
    )

    config.update({
        "temperature": task["temperature"],
        "chirality": [
            task["m"],
            task["n"],
        ],
        "l_def": task["l_def"],
        "buffer_pl": task["buffer_pl"],
        "N_defects": task["N_defects"],
        "defect_count_mode": task["defect_count_mode"],
        "expected_defects_per_replica": task["expected_defects_per_replica"],
        "actual_density_A_inv": task["actual_density"],
        "ensemble_total_defects": task["ensemble_total_defects"],
        "ensemble_actual_density_A_inv": task["ensemble_actual_density"],
        "structures": task["structures"],
        "data_root": str(task["data_root"]),
        "structure_root": str(task["run_root"]),
        **random_seeds.seed_fields(task),
        "lammps_seed": task["lammps_seed"],
        "lammps_replica": task["replica"],
        "lammps_repeats": task["lammps_repeats"],
        "density_A_inv": task["density"],
        "configuration_root": str(task["configuration_root"]),
        "md_sampling": {"n_samples": 1},
        "save_self_energy": task["save_self_energy"],
        "self_energy_cache": task["self_energy_cache"],
        "conductance_mode": task["conductance_mode"],
        "conductance_options": {
            "mu": mu_labels,
        },
    })

    if task["target_defect_density"] is not None:
        config["target_defect_density_A_inv"] = task[
            "target_defect_density"
        ]
    if task["uc_file"] is not None:
        config["uc_file"] = task["uc_file"]
        config["uc_sha256"] = task["uc_sha256"]

    # ele_T 仅在显式设置时写入 config：None 表示沿用 DPNEGF input.json
    # 模板值；不写入键可保证未设置时 provenance hash 与旧版一致。
    if task["ele_T"] is not None:
        config["ele_T"] = float(task["ele_T"])

    return config


# 必须保留的输入文件模式（相对于 run_root）
REQUIRED_INPUT_FILES = [
    "workflow_config.json",
    "*.in",           # LAMMPS 输入文件
    "*.data",         # LAMMPS 数据文件
    "*.xyz",          # 结构文件
    "POSCAR",         # VASP 输入
    "input.json",     # DPNEGF 输入配置
]


def cleanup_failed_directory(run_root):
    """
    清理失败目录中的输出文件和哨兵文件，只保留必须的输入文件。

    删除的内容包括：
    - 日志文件 (*.log, *.out, *.err)
    - 结果文件 (*.csv, *.txt, conductance_*)
    - SLURM 输出 (*.slurm-out, slurm-*.out)
    - 临时目录 (lammps/, dpnegf/, tmp/)
    - 完成标记文件 (*.done, *.flag, SUCCESS, FAILED)
    """
    if not run_root.exists():
        return

    # 要删除的文件模式
    output_patterns = [
        "*.log",
        "*.out",
        "*.err",
        "*.csv",
        "*.txt",
        "*.done",
        "*.flag",
        "*.slurm-out",
        "slurm-*.out",
        "conductance_*",
        "SUCCESS",
        "FAILED",
        "*.traj",
        "*.dump",
        "*.restart",
    ]

    # 要删除的目录
    dir_names = [
        "lammps",
        "dpnegf",
        "tmp",
        "__pycache__",
    ]

    deleted_count = 0

    # 删除匹配模式的文件
    for pattern in output_patterns:
        for file_path in run_root.glob(pattern):
            if file_path.is_file():
                try:
                    file_path.unlink()
                    deleted_count += 1
                except OSError:
                    pass

    # 删除特定目录
    for dir_name in dir_names:
        dir_path = run_root / dir_name
        if dir_path.exists() and dir_path.is_dir():
            try:
                import shutil
                shutil.rmtree(dir_path)
                deleted_count += 1
            except OSError:
                pass

    print(f"        [CLEANUP] 清理完成，删除 {deleted_count} 项")


def run_single_task(
    task,
    scheduler,
    workflow_dir,
):
    task_id = task["task_id"]
    run_root = task["run_root"]

    config = make_task_config(task)

    config_path = None
    start = time.time()

    try:
        # P0-4：在覆盖 workflow_config.json 之前，先校验目录中已有完成结果
        # 的 provenance。只有旧结果的 provenance hash 与当前 config hash 完全
        # 一致才允许复用；不一致或无法确认时 fail-safe 报错，禁止覆盖旧配置
        # 并禁止复用旧结果。
        stage_dir = workflow_dir / "stage"
        if str(stage_dir) not in sys.path:
            sys.path.insert(0, str(stage_dir))
        negf_provenance = importlib.import_module("negf_provenance")
        new_hash = negf_provenance.compute_negf_config_hash(config)

        if (run_root / "lammps/data.lmp").is_file():
            import random_seeds
            metadata = run_root / "defects.json"
            saved = json.loads(metadata.read_text(encoding="utf-8")) if metadata.is_file() else {}
            random_seeds.check_resume(config, saved)

        if run_root.is_dir():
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
        ]

        print(
            f"[START] {task_id}",
            flush=True,
        )

        print(
            f"        root    = {run_root}",
            flush=True,
        )

        print(
            f"        l_def   = {task['l_def']}",
            flush=True,
        )

        print(
            f"        defects = {task['N_defects']}",
            flush=True,
        )

        print(
            f"        density = "
            f"{task['density']:.6f} A^-1",
            flush=True,
        )

        print(
            f"        replica = "
            f"{task['replica']}/{task['lammps_repeats']}",
            flush=True,
        )

        print(
            f"        seeds   = "
            f"structure:{task['seed']} "
            f"lammps:{task['lammps_seed']}",
            flush=True,
        )

        result = subprocess.run(
            cmd,
            cwd=workflow_dir,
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

        return (
            task_id,
            result.returncode,
        )

    except Exception as exc:
        elapsed = time.time() - start

        print(
            f"[ERROR] {task_id}: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )

        print(
            f"[FAIL] {task_id} "
            f"elapsed={elapsed / 60:.1f} min",
            flush=True,
        )

        return (
            task_id,
            1,
        )

    finally:
        if config_path is not None:
            config_path.unlink(
                missing_ok=True
            )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "并行运行不同长度的 "
            "LAMMPS + DPNEGF 工作流"
        )
    )

    parser.add_argument(
        "--scheduler",
        choices=[
            "local",
            "slurm",
        ],
        default="slurm",
    )

    parser.add_argument(
        "--max-parallel",
        type=int,
        default=16,
        help=(
            "同时启动的独立 workflow 数。默认不限制，"
            "即一次启动全部展开任务；例如 3 个配置 × 5 次重复 = 15。"
            "需要限制提交并发时再显式指定该参数。"
        ),
    )

    parser.add_argument(
        "--lammps-repeats",
        type=int,
        default=DEFAULT_LAMMPS_REPEATS,
        help=(
            "每个温度/手性/缺陷配置独立运行的 LAMMPS 次数。"
            "每次使用不同 lammps_seed，并且只取最后一帧做 DPNEGF。"
        ),
    )

    parser.add_argument(
        "--workflow-dir",
        default=str(Path(__file__).resolve().parent),
        help=(
            "工作流代码目录，默认使用 batch_generate.py 所在目录。"
            "这样从 workflow_2 运行时会自动使用 workflow_2/run_multi.py "
            "及 workflow_2/stage，而不会误调用其他工作流副本。"
        ),
    )

    parser.add_argument(
        "--data-root",
        default=TEMPLATE["data_root"],
    )

    parser.add_argument(
        "--skip-conductance",
        action="store_true",
        help="跳过批次结束后的跨 replica 电导汇总。",
    )

    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="任务失败后的最大重试次数，默认 2 次。",
    )

    args = parser.parse_args()

    if args.max_parallel is not None and args.max_parallel < 1:
        raise ValueError(
            "--max-parallel 必须大于 0"
        )

    if args.lammps_repeats < 1:
        raise ValueError(
            "--lammps-repeats 必须大于 0"
        )

    workflow_dir = Path(
        args.workflow_dir
    ).resolve()

    base_root = Path(
        args.data_root
    ).resolve()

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

    cnt_geometry = load_cnt_geometry(
        workflow_dir
    )

    # 导入 NEGF provenance 工具（与 stage 共享同一 config hash 定义）。
    negf_provenance = importlib.import_module("negf_provenance")

    tasks = build_tasks(
        base_root=base_root,
        cnt_geometry=cnt_geometry,
        lammps_repeats=args.lammps_repeats,
    )

    if not tasks:
        print("[INFO] 没有需要运行的任务")
        return 0

    if args.max_parallel is None:
        max_workers = len(tasks)
    else:
        max_workers = min(
            args.max_parallel,
            len(tasks),
        )

    print("=" * 70)
    print(f"[INFO] 总任务数:       {len(tasks)}")
    print(f"[INFO] 每配置轨迹数:   {args.lammps_repeats}")
    print(f"[INFO] 独立任务目录数: {len(tasks)}")
    print(f"[INFO] 并行 workflow:  {max_workers}")
    print(f"[INFO] scheduler:      {args.scheduler}")
    print(f"[INFO] workflow_dir:   {workflow_dir}")
    print(f"[INFO] data_root:      {base_root}")

    print("[INFO] 任务目录：")

    for task in tasks:
        print(
            f"  {task['task_id']}\n"
            f"    -> {task['run_root']}\n"
            f"       lammps_seed={task['lammps_seed']}"
        )

    print("=" * 70)

    all_results = {}
    retry_counts = {}
    start = time.time()

    # 准备任务队列，支持重试
    pending_tasks = list(tasks)
    completed_tasks = set()

    while pending_tasks:
        # 每个 task 都有独立 run_root，
        # 因此不再按温度/手性分组串行。
        with ThreadPoolExecutor(
            max_workers=max_workers
        ) as executor:
            future_to_task = {
                executor.submit(
                    run_single_task,
                    task,
                    args.scheduler,
                    workflow_dir,
                ): task
                for task in pending_tasks
            }

            # 清空待处理列表，准备收集下一轮（重试）任务
            pending_tasks = []

            for future in as_completed(
                future_to_task
            ):
                task = future_to_task[future]
                task_id = task["task_id"]

                try:
                    result = future.result()
                    returncode = result[1]
                except Exception as exc:
                    print(
                        f"[ERROR] 未捕获异常 "
                        f"{task_id}: "
                        f"{type(exc).__name__}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    returncode = 1

                # 检查任务是否成功
                if returncode == 0:
                    all_results[task_id] = (task_id, 0)
                    completed_tasks.add(task_id)
                else:
                    # 任务失败，检查是否需要重试
                    current_retries = retry_counts.get(task_id, 0)

                    if current_retries < args.max_retries:
                        retry_counts[task_id] = current_retries + 1

                        print(
                            f"[RETRY] {task_id} "
                            f"第 {retry_counts[task_id]}/{args.max_retries} 次重试",
                            flush=True,
                        )

                        # 清理失败目录
                        cleanup_failed_directory(task["run_root"])

                        # 将任务加入下一轮重试队列
                        pending_tasks.append(task)
                    else:
                        # 重试次数已用完
                        print(
                            f"[MAX_RETRY] {task_id} "
                            f"已达到最大重试次数 {args.max_retries}，放弃",
                            flush=True,
                        )
                        all_results[task_id] = (task_id, returncode)
                        completed_tasks.add(task_id)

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

    if retry_counts:
        total_retries = sum(retry_counts.values())
        print(f"总重试次数: {total_retries}")

    print(
        f"总耗时: "
        f"{elapsed / 60:.1f} min"
    )

    if failed:
        print("失败任务：")

        for task_id in failed:
            print(f"  {task_id}")

        return 1

    if not args.skip_conductance:
        print("\n" + "=" * 70)
        print("[INFO] 全部 workflow 成功，开始跨 replica 汇总电导")

        collect_cmd = [
            sys.executable,
            str(collect_script),
            "--root",
            str(base_root),
            "--expected-replicas",
            str(args.lammps_repeats),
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
