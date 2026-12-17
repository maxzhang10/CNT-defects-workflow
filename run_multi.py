#!/usr/bin/env python3
import argparse
import subprocess
import sys
import os
import shutil
import json
from pathlib import Path

# 让编排层与各 stage 脚本共用同一份 logkit
_STAGE_DIR = Path(__file__).resolve().parent / "stage"
if str(_STAGE_DIR) not in sys.path:
    sys.path.insert(0, str(_STAGE_DIR))
import logkit as L
import random_seeds
from slurm_utils import SlurmQueryError, wait_for_jobs, check_flags, get_stage_state
from negf_provenance import result_is_readable
import cnt_geometry
from geometry_mode import DENSITY_LAYOUTS, geometry_mode, sw_layout, uses_density_only_5775
from defect_angles import format_defect_record, sw_direction
from cluster_inputs import input_directory, validate_templates

def run_cmd(cmd, dry_run=False, env=None, cwd=None):
    L.run(" ".join(map(str, cmd)))
    if dry_run:
        return
    subprocess.run(cmd, check=True, env=env, cwd=cwd)


def collect_job_ids(workdirs, kind):
    """
    收集仍处于提交状态的 SLURM job_id。

    已完成或已失败的阶段即使残留旧 job_id.txt，也不能再次加入 squeue
    查询；否则已完成作业的旧 job ID 会触发 Invalid job id specified。
    """
    ids = []
    for w in workdirs:
        workdir = Path(w)
        state = get_stage_state(workdir, kind)
        if state in {"done", "failed", "inconsistent", "not_started"}:
            continue

        job_id_file = workdir / "job_id.txt"
        if state not in {"submitted", "running"}:
            continue
        if not job_id_file.exists():
            continue

        jid = job_id_file.read_text().strip()
        if jid and jid != "local":
            ids.append(jid)
    return ids


def barrier_and_check(workdirs, kind, poll_interval, dry_run):
    """
    SLURM 屏障：等这批 workdir 的作业全部离开队列，再按 flag 检查成败。
    kind: "lammps" 或 "dpnegf"。任一失败/缺失 flag 时抛错，阻止进入下一阶段。
    """
    if dry_run:
        L.info(f"[dry-run] 跳过 {kind} SLURM 屏障等待")
        return

    job_ids = collect_job_ids(workdirs, kind)
    wait_for_jobs(job_ids, poll_interval=poll_interval, label=kind.upper())

    done_dirs, failed_dirs, missing_dirs = check_flags(workdirs, kind)
    L.info(f"{kind} 结果: 完成={len(done_dirs)} 失败={len(failed_dirs)} 缺flag={len(missing_dirs)}")

    # P1-10：done flag 不等于成功。对 DPNEGF，进一步校验结果文件
    # output/negf.out.pth 存在、非空且可读取；损坏/缺失的 done 目录视作失败，
    # 让 batch_generate 的 per-task 重试能捕获，而不是拖到批次末尾电导汇总。
    if kind == "dpnegf":
        bad_result_dirs = []
        for d in done_dirs:
            if not result_is_readable(d):
                bad_result_dirs.append(d)
        if bad_result_dirs:
            for d in bad_result_dirs:
                L.error(
                    f"dpnegf done flag 存在但结果文件缺失/空/不可读取: {d}"
                )
            # 把这些目录从 done 移到 failed，让下面的统一报错生效。
            done_dirs = [d for d in done_dirs if d not in set(bad_result_dirs)]
            failed_dirs.extend(bad_result_dirs)

    if failed_dirs or missing_dirs:
        for d in failed_dirs:
            L.error(f"{kind} 失败: {d}（见 {kind}_failed.flag / slurm-*.err）")
        for d in missing_dirs:
            L.error(f"{kind} 无 done/failed flag（作业可能被杀或超时）: {d}")
        raise RuntimeError(
            f"{kind} 阶段有作业未成功，已中止后续阶段。"
            f"修复后删除对应 {kind}_failed.flag / *_submitted.flag 重跑。"
        )


def dpnegf_barrier_and_check(workdirs, root, config, poll_interval, dry_run):
    """查询重试耗尽时清理本次 DPNEGF 缓存，并保留查询失败状态。"""
    try:
        barrier_and_check(workdirs, "dpnegf", poll_interval, dry_run)
    except SlurmQueryError:
        if not dry_run:
            L.warn("DPNEGF 的 squeue 查询重试耗尽，清理本次任务的输出缓存")
            try:
                clean_dpnegf_cache_for_config(root, config)
            except Exception as cleanup_exc:
                L.error(f"DPNEGF 查询失败后的缓存清理也失败: {cleanup_exc}")
        raise


def has_dump_files(p: Path) -> bool:
    """
    判断目录下是否存在 LAMMPS dump 文件。
    避免把 dump2fdf_batch.py 这种脚本误判为 dump。
    """
    if not p.is_dir():
        return False

    for f in p.iterdir():
        if not f.is_file():
            continue

        name = f.name

        if f.suffix in {".dump", ".lammpstrj"}:
            return True

        if name == "dump":
            return True

        if name.startswith("dump.") or name.startswith("dump_") or name.startswith("dump-"):
            return True

    return False


def is_leaf_structure_dir(p: Path) -> bool:
    """
    判断是否是结构目录，例如:
        data/300K/5_5/DV_DV

    支持三种情况：
    1. dump 直接在结构目录下
    2. dump 在结构目录/lammps 下
    3. dump 已在 DPNEGF 全部成功后被 remove_lammps_dump_files 清理，
       但 dpnegf/ 输入目录仍在（已完成 replica 重跑时靠此识别，
       后续由 sub_dpnegf 的 done+provenance 校验跳过）
    """
    if not p.is_dir():
        return False

    if p.name in {"dpnegf", "lammps"}:
        return False

    # 情况 1：dump 直接在结构目录下
    if has_dump_files(p):
        return True

    # 情况 2：dump 在结构目录/lammps 下
    lammps_dir = p / "lammps"
    if has_dump_files(lammps_dir):
        return True

    # 情况 3：dump 已清理，DPNEGF 输入目录仍在
    if (p / "dpnegf").is_dir():
        return True

    return False


def find_structure_dirs(root: Path):
    """
    返回真正的结构目录，而不是 lammps 目录。

    例如返回:
        data/300K/5_5/DV_DV

    不返回:
        data/300K/5_5/DV_DV/lammps
    """
    root = root.resolve()

    # 如果 root 本身就是 lammps 目录，则返回它的父目录
    if root.name == "lammps" and has_dump_files(root):
        return [root.parent]

    # 如果 root 本身就是结构目录
    if is_leaf_structure_dir(root):
        return [root]

    dirs = []

    # 优先从所有 lammps 目录反推结构目录
    for lammps_dir in root.rglob("lammps"):
        # 跳过 dpnegf/<timestep>/lammps 这样的情况，只检查父目录名
        if lammps_dir.parent.name == "dpnegf":
            continue

        if has_dump_files(lammps_dir):
            dirs.append(lammps_dir.parent)

    # 兼容 dump 直接放在结构目录下的情况
    for p in root.rglob("*"):
        if is_leaf_structure_dir(p):
            dirs.append(p)

    return sorted(set(dirs))


def find_poscar_structure_dirs(root: Path):
    """Find structure directories containing POSCAR for md_steps=0."""
    root = root.resolve()
    if (root / "POSCAR").is_file():
        return [root]
    dirs = set()
    for path in root.rglob("POSCAR"):
        if path.is_file():
            # ele_multi_defects_ele.py writes POSCAR under <structure>/lammps.
            dirs.add(path.parent.parent.resolve() if path.parent.name == "lammps" else path.parent.resolve())
    return sorted(dirs)

def is_lammps_workdir(p: Path, lammps_device="gpu") -> bool:
    """
    判断是否是 LAMMPS 工作目录。
    例如:
        data/300K/5_5/DV_DV/lammps
    """
    if not p.is_dir():
        return False

    if p.name != "lammps":
        return False

    required = ["data.lmp", "in.lammps", "run.sh"]

    if not all((p / name).exists() for name in required):
        return False

    # 力场文件：cpu 使用 CH.airebo-m，gpu 使用任意 *.pth。
    if not list(p.glob("CH.airebo-m" if lammps_device == "cpu" else "*.pth")):
        return False

    return True


def find_lammps_workdirs(root: Path, lammps_device="gpu"):
    """
    在 root 下递归寻找所有 lammps 工作目录。
    """
    if is_lammps_workdir(root, lammps_device):
        return [root]

    workdirs = []
    for p in root.rglob("lammps"):
        if is_lammps_workdir(p, lammps_device):
            workdirs.append(p)

    return sorted(set(workdirs))

def is_dpnegf_workdir(p: Path) -> bool:
    """
    判断是否是 DPNEGF 工作目录。
    例如:
        data/300K/5_5/DV_DV/dpnegf/40000
    """
    if not p.is_dir():
        return False

    required = [
        "input.json",
        "run.py",
        "run.sh",
    ]

    for name in required:
        if not (p / name).exists():
            return False

    if not list(p.glob("*.xyz")):
        return False

    # P2-12：接受任意合法名称的 .pth 模型文件，不硬编码 nnenv*.pth。
    # staging 阶段接受任意 *.pth，工作目录检查应与之一致。
    if not list(p.glob("*.pth")):
        return False

    return True


def find_dpnegf_workdirs_from_structures(structure_dirs):
    """
    只从本轮识别到的结构目录中寻找 DPNEGF 工作目录，
    避免扫到旧的漂移目录或者其他历史残留。
    """
    workdirs = []

    for struct_dir in structure_dirs:
        dpnegf_root = struct_dir / "dpnegf"

        if not dpnegf_root.exists():
            continue

        # 兼容 dpnegf 本身就是工作目录的情况
        if is_dpnegf_workdir(dpnegf_root):
            workdirs.append(dpnegf_root)

        # 常规情况：dpnegf/40000, dpnegf/80000, ...
        for p in dpnegf_root.rglob("*"):
            if is_dpnegf_workdir(p):
                workdirs.append(p)

    return sorted(set(workdirs))

def clean_dpnegf_output_cache(root, save_self_energy=False, self_energy_save_path=None):
    """
    在 root 目录下递归寻找所有 */output/ 目录，并清理：

    1. output/self_energy 目录（save_self_energy=True 时保留）
    2. output/HS_device.h5
    3. output/HS_lead_L.h5
    4. output/HS_lead_R.h5
    5. output/profile_report_ham_init.html（save_self_energy=True 时保留）
    6. output/profile_report_negf.html（save_self_energy=True 时保留）

    P2-6：若配置中 self_energy_cache.save_path 指向 leaf 下的独立目录
    （如 ./self_energy/，而非 output/self_energy），也一并清理，否则
    即使 save_self_energy=False，实际 ./self_energy/ 仍会保留。

    只清理形如 */output/... 或配置指定的路径，避免误删其他同名文件。
    """
    root = Path(root).resolve()

    if not root.exists():
        L.error(f"清理缓存时 root 不存在: {root}")
        return

    removed_dirs = 0
    removed_files = 0

    hs_files = [
        "HS_device.h5",
        "HS_lead_L.h5",
        "HS_lead_R.h5",
    ]
    if not save_self_energy:
        hs_files.extend([
            "profile_report_ham_init.html",
            "profile_report_negf.html",
        ])

    # 解析配置中的自能缓存路径名（可能是 "self_energy"、"./self_energy/" 等）。
    se_dirname = None
    if self_energy_save_path:
        se_path = Path(self_energy_save_path)
        if se_path.is_absolute():
            # 绝对路径是跨 leaf / 跨 replica 的共享缓存（按手性区分），
            # 由用户自行管理，不随 leaf 缓存一起清理；也避免把路径
            # 最后一段误当作 leaf 内的目录名删除同名目录。
            L.clean(
                f"self_energy_cache.save_path 为绝对路径，跳过自动清理: {se_path}"
            )
        else:
            # 取相对路径的最后一段作为目录名（如 "./self_energy/" -> "self_energy"）。
            se_dirname = se_path.name or se_path.parent.name
            # 若 save_path 是 output/self_energy，则已被下面的 output 循环覆盖。
            if se_path.parts and se_path.parts[0] == "output":
                se_dirname = None  # 已在 output 循环中处理

    for output_dir in sorted(root.rglob("output")):
        if not output_dir.is_dir():
            continue

        leaf_dir = output_dir.parent

        # 1. 删除 output/self_energy 目录（如配置要求保存则跳过）
        self_energy_dir = output_dir / "self_energy"
        if self_energy_dir.is_dir() and not save_self_energy:
            L.clean(f"rm -r {self_energy_dir}")
            shutil.rmtree(self_energy_dir)
            removed_dirs += 1

        # P2-6：删除配置指定的独立自能缓存目录（如 leaf/self_energy）。
        if se_dirname:
            alt_se_dir = leaf_dir / se_dirname
            if alt_se_dir.is_dir() and not save_self_energy:
                L.clean(f"rm -r {alt_se_dir}")
                shutil.rmtree(alt_se_dir)
                removed_dirs += 1

        # 2. 删除 HS 矩阵文件及无需保留的性能报告
        for fname in hs_files:
            fpath = output_dir / fname
            if fpath.is_file():
                L.clean(f"rm {fpath}")
                fpath.unlink()
                removed_files += 1

    if save_self_energy:
        L.clean(f"保留 self_energy 目录，已清理 HS 文件: {removed_files} 个")
    else:
        L.clean(f"已清理 self_energy 目录: {removed_dirs} 个，HS 文件: {removed_files} 个")


def clean_dpnegf_cache_for_config(root, config):
    """按本次运行配置清理 DPNEGF 输出缓存。"""
    save_self_energy = config.get("save_self_energy", False)
    if not isinstance(save_self_energy, bool):
        raise ValueError("save_self_energy must be a boolean")
    se_cache = config.get("self_energy_cache", {})
    se_save_path = se_cache.get("save_path") if isinstance(se_cache, dict) else None
    clean_dpnegf_output_cache(
        root,
        save_self_energy=save_self_energy,
        self_energy_save_path=se_save_path,
    )


def remove_lammps_dump_files(lammps_dir: Path) -> int:
    """Remove .dump trajectories only after dump->FDF conversion succeeded."""
    removed = 0
    if not lammps_dir.is_dir():
        return removed
    for dump_file in lammps_dir.rglob("*.dump"):
        if dump_file.is_file():
            dump_file.unlink()
            removed += 1
            L.clean(f"rm {dump_file}")
    return removed


def build_collect_conductance_cmd(
    python: str,
    script: Path,
    root: Path,
    configuration_dirs: list[Path],
) -> list[str]:
    """Build the collect_md_conductance.py invocation.

    collect_md_conductance.py only accepts --root / --configuration-dir /
    --configuration-settings -- it has no --config / --structure-dir options,
    so passing those makes argparse raise "ambiguous option" *after* all the
    expensive DPNEGF work has finished. Conductance values (Ef/Ec/Ev) and the
    transport temperature are read by the collector directly from each
    replica's negf.out.pth (precomputed by DPNEGF), so no external energy
    reference or temperature needs to be passed here.
    """
    cmd = [
        python,
        str(script),
        "--root",
        str(root),
    ]
    for struct_dir in configuration_dirs:
        cmd.extend(["--configuration-dir", str(struct_dir)])
    return cmd


def main():
    parser = argparse.ArgumentParser(
        description="CNT workflow: eledefects -> dump -> fdf -> xyz -> copy dpnegf input"
    )

    parser.add_argument(
        "--root",
        default=None,
        help="数据根目录。可以是总目录 data，也可以是单个结构目录，例如 data/300K/5_5/5775",
    )

    parser.add_argument(
        "--stage",
        default=str(Path(__file__).resolve().parent / "stage"),
        help="脚本所在目录，默认是本工作流的 stage",
    )

    parser.add_argument(
        "--python",
        default=sys.executable,
        help="指定 Python 解释器，默认使用当前环境的 python",
    )

    parser.add_argument(
        "--config",
        default=None,
        help="config.json 路径。如果提供，会通过环境变量 CNT_CONFIG 传给 eledefects.py",
    )


    parser.add_argument(
        "--skip-ele",
        action="store_true",
        help="跳过 eledefects.py，只执行后续 dump2fdf/fdf2xyz/copy_input",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只打印命令，不实际执行",
    )

    parser.add_argument(
    "--skip-dpnegf",
    action="store_true",
    help="跳过 DPNEGF 运行，只生成 DPNEGF 输入文件",
    )

    parser.add_argument(
        "--skip-conductance",
        action="store_true",
        help="跳过最终的电导日志收集",
    )

    parser.add_argument(
        "--conductance-python",
        default=None,
        help="运行电导收集脚本的 Python；默认复用 --python（需要 torch）",
    )

    parser.add_argument(
        "--scheduler",
        choices=["local", "slurm"],
        default="slurm",
        help="local: 逐个 bash run.sh 阻塞跑; slurm: 批量 sbatch 提交后按阶段屏障等待",
    )

    parser.add_argument(
        "--poll-interval",
        type=int,
        default=30,
        help="slurm 模式下 squeue 轮询间隔（秒）",
    )
    parser.add_argument('--phase', choices=('all', 'lammps', 'dpnegf', 'band_gap'), default='all')
    args = parser.parse_args()
    if args.phase == 'dpnegf':
        args.skip_ele = True
        args.skip_conductance = True
    if args.phase == 'lammps':
        args.skip_dpnegf = True
        if args.skip_ele:
            raise ValueError('--phase lammps cannot be combined with --skip-ele')

    stage = Path(args.stage).resolve()
    py = args.python

    if args.config is not None:
        config_path = Path(args.config).resolve()
    else:
        config_path = Path(__file__).resolve().parent / "config_multi.json"

    if not config_path.exists():
        raise FileNotFoundError(f"config 不存在: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    scattering_only = geometry_mode(config, args.phase) == "scattering_only"
    direction = sw_direction(config)
    if "defect_density" in config:
        from batch_config import resolve_scattering_config
        config = resolve_scattering_config(config)
    config = random_seeds.resolve_config(config)

    if args.phase == 'band_gap':
        from band_gap import run_replica
        run = Path(args.root).resolve() if args.root else config_path.parent
        if args.dry_run:
            L.info(f"band_gap ({args.scheduler}): {run}")
            return
        templates = validate_templates("cpu", "band_gap", stage.parent)
        run_replica(run, templates, args.scheduler, args.poll_interval)
        return

    # MD 步数：dump2fdf 用它作为 --every，保证只抽出最后一帧。
    # 必须与 in.lammps 里 `run <N>` 一致（同由 config.md_steps 驱动）。
    md_steps = int(config.get("md_steps", 40000))
    if md_steps < 0:
        raise ValueError("md_steps must be greater than or equal to zero")

    # LAMMPS 模式：
    #   "md" （缺省）NVT 热退火，温度/步数/种子由 config 驱动；
    #   "opt" 只做几何优化（模板为 input_files/<device>_cluster/lammps/opt.lammps，
    #         拷贝后命名为 in.lammps），不消费 md_steps。
    lammps_mode = config.get("lammps_mode", "md")
    if lammps_mode not in ("md", "opt"):
        raise ValueError(
            f"lammps_mode 必须为 'md' 或 'opt'，当前值: {lammps_mode}"
        )

    # 是否需要运行 LAMMPS：md 模式 md_steps=0 时直接用 POSCAR 跳过；
    # opt 模式始终要跑（优化本身就是 LAMMPS 任务）。
    run_lammps = (lammps_mode == "opt") or (md_steps > 0)

    # 独立轨迹模式：一次 run_multi.py 对应一条 LAMMPS 轨迹，
    # 后续固定只提取 md_steps 对应的最后一帧。

    if args.root is not None:
        root = Path(args.root).resolve()
    else:
        if "data_root" not in config:
            raise KeyError("config 中没有定义 data_root")
        root = Path(config["data_root"]).resolve()

    delivered_config = root / "workflow_config.json"
    if args.phase == 'dpnegf' and delivered_config.is_file() and delivered_config != config_path:
        delivered = json.loads(delivered_config.read_text(encoding="utf-8"))
        geometry_mode(delivered, "dpnegf")
        random_seeds.check_resume(config, delivered)
    resume_inputs = args.phase in ("lammps", "all") and (root / "lammps/data.lmp").exists()
    if resume_inputs:
        metadata = root / "defects.json"
        saved = json.loads(metadata.read_text(encoding="utf-8")) if metadata.is_file() else {}
        random_seeds.check_resume(config, saved)
    if args.phase == 'dpnegf' and not args.dry_run:
        from split_workflow import imported_status
        status = imported_status(root)
        if status != 'pending':
            L.skip(f'DPNEGF {status}: {root}')
            if status == 'failed':
                raise SystemExit(1)
            return

    ele_defects_script = stage / "ele_multi_defects_ele.py"
    sub_lammps_script = stage / "sub_lmps.py"
    sub_dpnegf_script = stage / "sub_dpnegf.py"
    collect_conductance_script = stage / "collect_md_conductance.py"

    dump2fdf = stage / "dump2fdf_batch.py"
    fdf2xyz = stage / "fdf2xyz.py"
    copy_input = stage / "copy_input_dpnegf.py"

    

    required_scripts = [dump2fdf, fdf2xyz, copy_input]

    if not args.skip_ele:
        required_scripts = [ele_defects_script, sub_lammps_script] + required_scripts

    if not args.skip_dpnegf:
        required_scripts.append(sub_dpnegf_script)
        if not args.skip_conductance:
            required_scripts.append(collect_conductance_script)

    missing_scripts = [p for p in required_scripts if not p.is_file()]
    if missing_scripts:
        raise FileNotFoundError(
            "缺少工作流脚本:\n" + "\n".join(f"  {p}" for p in missing_scripts)
        )


    if not root.exists():
        L.warn(f"root 目录不存在，先创建: {root}"); root.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()



    env["CNT_CONFIG"] = str(config_path)

    # 当前 run_multi.py 只负责一个明确的工作根目录。
    # 将它显式传给结构生成脚本，避免 data_root 的旧目录规则
    # 把多个 replica 写到共同的配置目录。
    env["CNT_STRUCTURE_ROOT"] = str(root)

    L.info(f"CNT_CONFIG         = {config_path}")
    L.info(f"CNT_STRUCTURE_ROOT = {root}")
    L.info(f"root               = {root}")
    L.info(f"stage              = {stage}")

    # ---- 结构构成摘要：便于核对 DPNEGF 电极 / 输运区划分 ----
    # 输出到每个 replica 自己的 workflow.log（batch_generate 把
    # run_multi 的 stdout 重定向到 run_root/workflow.log）。
    m, n = int(config["chirality"][0]), int(config["chirality"][1])
    info = None if scattering_only or config.get("structure_mode") == "assemble" else cnt_geometry.describe_structure(
        m, n,
        float(config["r_max"]),
        int(config["l_def"]),
        config.get("buffer_pl"),
        release_uc=config.get(
            "release_uc", cnt_geometry.RELEASE_UC_PER_SIDE
        ),
        uc_file=config.get("uc_file"),
        uc_sha256=config.get("uc_sha256"),
    )
    L.phase(0, 7, "结构构成摘要")
    if scattering_only:
        L.info(f"  纯散射区 ({m},{n})，长度 {config['l_def']} UC，所有原子自由")
    elif info is None:
        assembly = config["assembly"]
        L.info(f"  模式             : 搭积木 ({m},{n})")
        L.info(f"  散射区长度       : {assembly['scatter_uc_count']} UC")
        L.info(f"  每个 PL         : {assembly['layout']['l_PL_uc']} UC")
        L.info(f"  每侧构成        : 2 PL 电极 + {assembly['buffer_pl']} PL 缓冲")
        L.info(f"  缺陷模块数量     : {assembly['defect_counts']}")
    else:
        L.info(f"  手性/类型       : {info['chirality']}  ({info['kind']})")
        L.info(f"  总构成          : {info['composition']}")
        L.info(f"  原子构成        : {info['composition_atoms']}")
        L.info(f"  单胞长度 T      : {info['T_A']} Å")
        if config.get("uc_file"):
            L.info(f"  外部 UC         : {config['uc_file']}")
            L.info(f"  UC SHA-256      : {config.get('uc_sha256')}")
        L.info(f"  单胞原子数 N_uc : {info['N_uc']}")
        L.info(f"  每个 PL 含 uc   : {info['l_PL_uc']}")
        L.info(f"  每侧缓冲层      : {info['buffer_pl']} PL  "
               f"({'4PL加厚' if info['buffer_pl'] == 4 else '2PL'})")
        L.info(f"  每侧固定原子    : {info['fixed_atoms_per_side']}  "
               f"(2PL电极 + {info['buffer_pl']}PL缓冲，"
               f"其中靠中间 {info['released_uc_per_side']}uc / "
               f"{info['released_atoms_per_side']} 原子放开不固定)")
        L.info(f"  总 uc 数        : {info['total_uc']}")
        L.info(f"  总原子数        : {info['total_atoms']}")
    # DPNEGF 电极电子温度：未设置时沿用 input.json 模板值，不覆写
    ele_T = config.get("ele_T")
    L.info(f"  DPNEGF ele_T    : "
           f"{f'{ele_T} K' if ele_T is not None else '未设置（沿用 input.json 模板值）'}")

    # ============================================================
    # 0. 先运行 eledefects.py
    # ============================================================
    if not args.skip_ele:
        L.phase(1, 7, "生成缺陷几何 (eledefects)")
        if resume_inputs:
            if geometry_mode(saved) != geometry_mode(config):
                raise ValueError(f"已有 LAMMPS 结构的 geometry_mode 与配置不符: {root}")
            if saved.get("SW_direct", "random") != direction:
                raise ValueError(f"已有 LAMMPS 结构的 SW_direct 与配置不符: {root}")
            placement = sw_layout(config)
            if config.get("defect_layout") is None and sw_layout(saved) != placement:
                raise ValueError(f"已有 LAMMPS 结构的 SW_layout / SW_line 与配置不符: {root}")
            if saved.get("defect_layout") != config.get("defect_layout") or (
                config.get("defect_layout") in DENSITY_LAYOUTS and
                saved.get("target_defect_density_A_inv") != config.get("target_defect_density_A_inv")
            ):
                raise ValueError(f"已有 LAMMPS 结构的缺陷布局或目标浓度与配置不符: {root}")
            if (uses_density_only_5775(config) or placement != "random") and config["N_defects"] > 1:
                records = saved.get("defect_log", [])
                ranks = {record.get("neighbor_rank") for record in records}
                if len(records) != config["N_defects"] or not ranks <= {0, 1, 2}:
                    raise ValueError(f"已有多 5775 结构的近邻序号记录缺失或无效，请使用新目录生成: {root}")
            L.skip('Resume existing LAMMPS inputs')
            # batch_generate reopens workflow.log in write mode on each run.
            for record in saved.get("defect_log", []):
                if "sw_orientation" in record:
                    L.info(format_defect_record(record))
        else:
            if run_lammps:
                validate_templates(config.get('lammps_device', 'gpu'), 'lammps',
                                   Path(__file__).resolve().parent, lammps_mode)
            run_cmd(
                [py, str(ele_defects_script)],
                dry_run=args.dry_run,
                env=env,
            )
        # ============================================================
        # 0.5 运行lammps任务
        # ============================================================
        L.phase(2, 7, "LAMMPS 几何优化" if lammps_mode == "opt" else "LAMMPS 退火")
        lammps_workdirs = find_lammps_workdirs(root, config.get("lammps_device", "gpu"))

        if not run_lammps:
            L.info("md_steps=0，跳过 LAMMPS 运行，直接使用 POSCAR")
        elif not lammps_workdirs:
            raise RuntimeError(
                f"没有找到 LAMMPS 工作目录。请确认 {root} 下存在类似:\n"
                f"  data/300K/5_5/DV_DV/lammps\n"
                f"并且其中包含 data.lmp / in.lammps / 力场文件 / run.sh"
            )

        if run_lammps:
            L.info(f"找到 LAMMPS 工作目录: {len(lammps_workdirs)} 个")
            for i, w in enumerate(lammps_workdirs, 1):
                L.item(i, len(lammps_workdirs), w)
            for workdir in lammps_workdirs:
                run_cmd([py, str(sub_lammps_script), str(workdir), "--scheduler", args.scheduler, "--lammps-device", config.get("lammps_device", "gpu")], dry_run=args.dry_run, env=env)

        # SLURM 屏障：等所有 LAMMPS 作业跑完再进入 dump->fdf（后者依赖 dump 产物）。
        # local 模式下每个 sub_lmps 已阻塞跑完，这里等价于一次性 flag 复核。
        if run_lammps and args.scheduler == "slurm":
            barrier_and_check(
                lammps_workdirs, "lammps",
                poll_interval=args.poll_interval,
                dry_run=args.dry_run,
            )
    # ============================================================
    # 1. 查找含 dump 的结构目录
    # ============================================================
    L.phase(3, 7, "读取交付结构" if args.phase == 'dpnegf' else "dump -> fdf")
    structure_dirs = ([root] if args.phase == 'dpnegf' else
                      find_poscar_structure_dirs(root) if not run_lammps else find_structure_dirs(root))

    if not structure_dirs:
        raise RuntimeError(
            (
                f"没有找到结构目录。请确认 {root} 下存在 POSCAR 文件。"
                if not run_lammps else
                f"没有找到结构目录。请确认 {root} 下是否存在 dump / *.dump / *.lammpstrj 文件。\n"
                f"注意：eledefects.py 通常只生成 lammps 输入文件；如果还没运行 LAMMPS，就不会有 dump。"
            )
        )

    L.info(f"找到结构目录: {len(structure_dirs)} 个")
    for i, d in enumerate(structure_dirs, 1):
        L.item(i, len(structure_dirs), d)

    # ============================================================
    # 2. 每个结构目录单独 dump -> fdf
    # ============================================================
    for struct_dir in structure_dirs:
        if args.phase == 'dpnegf':
            continue
        outroot = struct_dir / "dpnegf"

        if not run_lammps:
            poscar_dir = struct_dir / "lammps" if (struct_dir / "lammps" / "POSCAR").is_file() else struct_dir
            if not (poscar_dir / "POSCAR").is_file():
                raise FileNotFoundError(f"md_steps=0 时找不到 POSCAR: {poscar_dir / 'POSCAR'}")
            if not args.dry_run and shutil.which("sgeom") is None:
                raise FileNotFoundError("md_steps=0 需要 sgeom 命令，但当前环境中未找到")
            run_cmd(["sgeom", "POSCAR", "STRUCT.fdf"], dry_run=args.dry_run, cwd=poscar_dir)
            if not args.dry_run:
                outroot.mkdir(parents=True, exist_ok=True)
                shutil.copy2(poscar_dir / "STRUCT.fdf", outroot / "STRUCT.fdf")
            continue

        lammps_dir = struct_dir / "lammps"

        if lammps_dir.exists():
            dump_root = lammps_dir
        else:
            dump_root = struct_dir

        # 已完成 replica 重跑：dump 已被 remove_lammps_dump_files 清理，
        # 结构目录是凭 dpnegf/ 目录识别出来的（is_leaf_structure_dir 情况 3），
        # 其 DPNEGF 输入已就绪，跳过 dump -> fdf。
        if not has_dump_files(dump_root):
            L.skip(f"无 dump 文件（DPNEGF 输入已存在），跳过 dump->fdf: {struct_dir}")
            continue

        if lammps_mode == "opt":
            # 几何优化产物是 optimization.dump / optimized.dump，
            # 其 timestep 是优化迭代步数，与 md_steps 无关。
            # 取最后一帧优化结构：--every 1 后由 --samples 1 截取末帧，
            # 同时允许 timestep 0（未做 minimize 时保底）。
            L.info("几何优化末帧采样: optimized.dump, samples=1")
            cmd = [
                py,
                str(dump2fdf),
                "--root",
                str(dump_root),
                "--outroot",
                str(outroot),
                "--dump-name",
                "optimized.dump",
                "--every",
                "1",
                "--samples",
                "1",
                "--no-skip-zero",
            ]
        else:
            # 每条独立 LAMMPS 轨迹只取最后一帧。
            # md_steps 必须与 in.lammps 中的 run <N> 一致。
            L.info(
                f"单轨迹末帧采样: timestep={md_steps}, samples=1"
            )

            cmd = [
                py,
                str(dump2fdf),
                "--root",
                str(dump_root),
                "--outroot",
                str(outroot),
                "--every",
                str(md_steps),
                "--samples",
                "1",
            ]
        # 两种结构模式都可能有左电极的近零 z 被 LAMMPS 包裹到盒子上边界。
        # dump2fdf 只在首个 PL 内还原该周期像，保持电极按 ID 的轴向连续性。
        if not scattering_only:
            left_pl_atoms = (
                config["assembly"]["layout"]["atoms_per_pl"]
                if config.get("structure_mode") == "assemble"
                else info["l_PL_uc"] * info["N_uc"]
            )
            cmd.extend(["--unwrap-left-pl-atoms", str(left_pl_atoms)])
        if args.phase == 'lammps':
            cmd.append('--require-frames')
            if lammps_mode == 'md':
                cmd.extend(['--start', str(md_steps), '--end', str(md_steps)])
        run_cmd(cmd, dry_run=args.dry_run, env=env)

    # ============================================================
    # 3. 对每个结构的 dpnegf 目录做 fdf -> xyz
    # ============================================================
    if args.phase != 'dpnegf':
        L.phase(4, 7, "fdf -> xyz")
    for struct_dir in structure_dirs:
        if args.phase == 'dpnegf':
            continue
        dpnegf_dir = struct_dir / "dpnegf"

        if not dpnegf_dir.exists():
            L.warn(f"dpnegf 目录不存在，跳过 fdf2xyz: {dpnegf_dir}")
            continue

        run_cmd(
            [
                py,
                str(fdf2xyz),
                "--root",
                str(dpnegf_dir),
                "--outroot",
                str(dpnegf_dir),
                "--config",
                str(config_path),
                *(["--no-swap-left-pl"] if scattering_only else []),
            ],
            dry_run=args.dry_run,
            env=env,
        )

    # ============================================================
    # 4. 复制 dpnegf 输入文件
    # ============================================================
    if args.phase == 'lammps':
        if not args.dry_run:
            from split_workflow import validate_structures
            validate_structures(root, config)
        return

    L.phase(5, 7, "复制 DPNEGF 输入")
    if args.phase == 'dpnegf' and not args.dry_run:
        from split_workflow import validate_structures
        validate_structures(root, config)
    project_root = Path(__file__).resolve().parent
    dpnegf_input_dir = input_directory(config.get('lammps_device', 'gpu'), 'dpnegf', project_root)

    if not dpnegf_input_dir.exists():
        raise FileNotFoundError(f"dpnegf input_dir 不存在: {dpnegf_input_dir}")

    # 找 dpnegf 模型文件
    model_files = sorted(dpnegf_input_dir.glob("*.pth"))

    if len(model_files) == 0:
        raise FileNotFoundError(
            f"dpnegf input_dir 中未找到 .pth 模型文件: {dpnegf_input_dir}"
        )

    if len(model_files) > 1:
        names = "\n".join(f"  {p.name}" for p in model_files)
        raise ValueError(
            f"dpnegf input_dir 中找到多个 .pth 模型文件，请只保留一个或手动指定：\n{names}"
        )

    model_file = model_files[0].name

    L.info(f"DPNEGF 模型文件 = {model_file}")

    resume_submitted_job = False
    for struct_dir in structure_dirs:
        dpnegf_dir = struct_dir / "dpnegf"

        if not dpnegf_dir.exists():
            L.warn(f"dpnegf 目录不存在，跳过 copy_input: {dpnegf_dir}")
            continue

        if args.phase == 'dpnegf' and not args.dry_run:
            leaf = next(dpnegf_dir.rglob('STRUCT.fdf')).parent
            if (leaf / 'dpnegf_submitted.flag').exists() and (leaf / 'job_id.txt').is_file():
                resume_submitted_job = True
                continue

        run_cmd(
            [
                py,
                str(copy_input),
                "--root",
                str(dpnegf_dir),
                "--input-dir",
                str(dpnegf_input_dir),
                "--model-file",
                model_file,
                "--config",
                str(config_path),
            ],
            dry_run=args.dry_run,
            env=env,
        )

    # ============================================================
    # 5. 运行所有刚刚建立好的 DPNEGF 工作目录
    # ============================================================
    if not args.skip_dpnegf:
        L.phase(6, 7, "运行 DPNEGF")
        dpnegf_workdirs = find_dpnegf_workdirs_from_structures(structure_dirs)

        if not dpnegf_workdirs:
            raise RuntimeError(
                "没有找到 DPNEGF 工作目录。请确认每个 leaf 目录下存在：\n"
                "  input.json / run.py / run.sh / *.xyz / *.pth\n"
                "常见目录应该类似：\n"
                "  data/300K/5_5/DV_DV/dpnegf/40000"
            )

        L.info(f"找到 DPNEGF 工作目录: {len(dpnegf_workdirs)} 个")
        for i, w in enumerate(dpnegf_workdirs, 1):
            L.item(i, len(dpnegf_workdirs), w)

        for workdir in dpnegf_workdirs:
            run_cmd(
                [
                    py,
                    str(sub_dpnegf_script),
                    str(workdir),
                    *(['--imported'] if args.phase == 'dpnegf' else []),
                    "--scheduler",
                    args.scheduler,
                ],
                dry_run=args.dry_run,
                env=env,
            )

        # SLURM 屏障：等所有 DPNEGF 作业跑完并检查 flag，再统一清理缓存。
        # local 模式下每个 sub_dpnegf 已阻塞跑完，可直接进入清理。
        if args.scheduler == "slurm" or resume_submitted_job:
            dpnegf_barrier_and_check(
                dpnegf_workdirs, root, config,
                poll_interval=args.poll_interval,
                dry_run=args.dry_run,
            )

        # 全部 DPNEGF 跑完后，对整棵 root 树统一清理一次缓存。
        # 注意：不要放在 for 循环内，否则 O(N^2) 全树遍历，
        # 且并行化后会误删其它 workdir 尚在使用的 self_energy / HS_*.h5。
        # slurm 屏障保证此刻所有作业都已结束，清理是安全的。
        if not args.dry_run:
            clean_dpnegf_cache_for_config(root, config)

            # 仅在本次发现的全部 DPNEGF 工作目录均成功后才删除对应 MD
            # 轨迹；任一 DPNEGF 失败会在屏障/本地运行处抛错并跳过这里。
            for struct_dir in structure_dirs:
                lammps_dir = struct_dir / "lammps"
                removed = remove_lammps_dump_files(lammps_dir)
                L.clean(f"DPNEGF 成功后清理 LAMMPS dump: {removed} 个 ({lammps_dir})")

        # ============================================================
        # 6. 收集本次 MD 对应的 DPNEGF 电导日志
        # ============================================================
        if not args.skip_conductance:
            L.phase(7, 7, "收集电导日志")

            conductance_python = shutil.which(args.conductance_python or py)
            if not args.dry_run and conductance_python is None:
                raise FileNotFoundError(
                    f"找不到电导收集 Python: {args.conductance_python or py}"
                )

            # 注意：collect_md_conductance.py 只接受 --root /
            # --configuration-dir / --configuration-settings，不接受
            # --config / --structure-dir（后者会让 argparse 报
            # ambiguous option 而在昂贵计算结束后失败）。
            # 电导值（Ef/Ec/Ev）与输运温度由收集器直接从每个 replica 的
            # negf.out.pth 读取（由 DPNEGF 预计算），无需在此传入外部能量
            # 参考或温度。
            cmd = build_collect_conductance_cmd(
                python=conductance_python or (args.conductance_python or py),
                script=collect_conductance_script,
                root=root,
                configuration_dirs=structure_dirs,
            )

            run_cmd(cmd, dry_run=args.dry_run, env=env)


if __name__ == "__main__":
    main()
