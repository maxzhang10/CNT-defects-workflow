# CNT 缺陷输运工作流

本仓库用于批量生成 CNT 缺陷结构，运行 LAMMPS 分子动力学或结构优化，生成 DPNEGF 输入并计算输运性质。批量入口是 `batch_generate.py`，单个目录入口是 `run_multi.py`。

旧模式可在 `batch.py` 的 `template` 或单个 `CHIRAL_CONFIGS` 条目中设置 `"defect_angle_range_deg": [0, 90]`，条目配置优先。缺省 `[0, 360]` 为全圆，保持旧版相同 seed 的采样结果。角度以管轴为中心，从横截面 +x 向 +y 增大；`[330, 390]` 表示跨越 0° 的 60° 扇区。两端必须是有限数字且满足 `0 < 上限 - 下限 <= 360`。范围约束构造缺陷时最终选中的 C 原子锚点，不约束邻近原子或后续 MD 运动；范围太窄无法满足缺陷数量和间距时会报错。此参数不控制 assemble 模式的模块旋转。

## 1. 运行前准备

在数据目录的 `batch.py` 顶层设置 `geometry_mode = "scattering_only"`，并在 `manage.sh` 中设置 `BATCH_PHASE="lammps"`，即可生成纯散射区。直接调用批入口时使用 `python batch_generate.py --config batch.py --phase lammps`。省略 `geometry_mode` 或设为 `"with_electrodes"` 会使用原有带电极结构。

纯散射管包含 `l_def` 个原胞，缺陷在整段内按原有边距与间距采样。MD 或优化时所有原子均可运动，末帧 FDF 和 XYZ 保留相同原子顺序。XYZ 的晶格后写入 `Properties=species:S:1:pos:R:3 pbc="F F T"`。该模式支持常规缺陷生成，末帧可以交给 CPU 集群的 `band_gap` 阶段。

### 5775 缺陷方向

在 `batch.py` 或 `batch.json` 的 `template`、单条配置或单次运行的 JSON 中设置 `SW_direct`。单条配置优先。带电极和纯散射区均支持，混合缺陷中只对抽到的 `5775` 生效。拼装模式使用已有模块，不重新选择 C–C 键。

```python
CHIRAL_CONFIGS = [
    dict(m=10, n=3, l_def=4, N_defects=3, structures=["5775"], SW_direct="ax", replicas=5),
    dict(m=10, n=3, l_def=4, N_defects=3, structures=["5775"], SW_direct="he", replicas=5),
]
```

| `SW_direct` | 每个 5775 锚点的选键规则 |
| --- | --- |
| `"random"`（缺省） | 从三个 C 近邻中独立随机选一个，允许重复。 |
| `"ax"` | 选旋转 90° 后与 Z 轴夹角最小的键。 |
| `"he"` | 选旋转 90° 后与 Z 轴夹角最大的键。 |

夹角按旋转后的三维无向键计算，范围为 0°～90°。夹角相差不超过 10⁻⁶° 时视为并列。将键指向 +Z 后，优先选择沿周向角增大方向倾斜的键。规则用于初始结构，后续优化或 MD 不锁定方向。

指定方向的批任务目录在 `_L` 前增加 `_SW_ax` 或 `_SW_he`，随机方向不加方向标记。多缺陷生成器在 `defects.json` 中记录 `SW_direct`，每条 5775 记录包含 `neighbor_rank`（0、1 或 2）、`neighbor_index`（从 1 开始）、`rotated_angle_deg`（旋转后夹角）和 `tilt_sign`（周向角增大为 +1，减小为 −1，轴向或垂直轴向为 0）。

纯 5775 的位置和方向都随机时（`SW_layout` 和 `SW_direct` 均为 `"random"` 或均省略），每个 replica 的 `workflow.log` 和 `defects.json` 中的 `defect_log` 会逐条记录 `sw_orientation` 和 `rotated_angle_deg`。角度取自刚旋转后的 C–C 键与 Z 轴，单位为度。对同一锚点的三个候选键，旋转后的最小角记为 `ax`，最大角记为 `he`，与两个极值都相差超过 10⁻⁶° 的角记为 `mid`。只有两种不同夹角时不会出现 `mid`。`mid` 仅用于输出分类，不改变随机选键。续跑时沿用已保存的分类，不重新判定旧记录。

### 5775 缺陷布点

当 `structures=["5775"]` 时，`SW_layout` 控制锚点位置，`SW_direct` 独立控制选键。两个参数都可以在 `template`、单条配置或单次运行的 JSON 中设置，单条配置覆盖模板。

- `"random"`（缺省）随机采样周向角和 Z 坐标，等价于原来的 `SW_line=False`。
- `"line"` 等价于 `SW_line=True`。单缺陷选择离缺陷区中心最近的可用碳原子。多缺陷在各等分点附近选取碳原子，优先让周向角集中，再减小轴向偏差。
- `"z_uniform"` 先用相同的结构 seed 生成 `line` 锚点，再在每个锚点的实际 Z 层内，从满足角度和间距约束的碳位点中随机选一个。层内 Z 容差为 10⁻⁹ Å。每对锚点的轴向间距与 `line` 一致。若某层只有一个可用位点，程序保留该点并在日志中提示。

同一条配置中使用 `SW_layout` 或旧参数 `SW_line` 即可。若两者同时出现且含义冲突，程序会报错。下面的配置可在相同轴向分布和选键规则下比较两种周向分布。

```python
CHIRAL_CONFIGS = [
    dict(m=16, n=0, l_def=12, N_defects=4, structures=["5775"],
         SW_direct="ax", SW_layout=layout, replicas=1)
    for layout in ("line", "z_uniform")
]
```

带电极和纯散射区均可使用 `l_def` 或 `length_angstrom` 搭配 `N_defects` 或 `defect_density`。例如下面的带电极配置生成两种手性各五个结构。

```python
temperatures = [300]
lammps_mode = "opt"
template = {"buffer_pl": 2, "release_uc": 0, "md_steps": 0}
CHIRAL_CONFIGS = [
    dict(m=m, n=0, l_def=units, N_defects=count, structures=["5775"],
         SW_direct="ax", SW_line=True, replicas=1)
    for m in (16, 17)
    for units, count in [(1, 0), (3, 1), (5, 1), (9, 1), (13, 1)]
]
```

缺陷区长度为 `L = l_def × T`。第 `i` 个目标锚点位于 `z₀ + i × L / (N + 1)`。带电极时，`z₀` 是左电极和整个左缓冲区的总长度，`release_uc` 不改变该边界。纯散射区从 0 开始，计算等分锚点间距时考虑 Z 方向周期性。两种模式均保留 1.42 Å 端部边距、4.26 Å 最小中心间距和 `defect_angle_range_deg`。混合缺陷及拼装模式不受此开关影响。

指定长度且开启等分布点时，目录名增加 `_line` 或 `_z_uniform`。`defects.json` 中的 `z_start_angstrom` 和 `target_z_angstrom` 使用完整结构的 Z 坐标，`defect_log` 记录旋转前实际锚点的周向角和 Z 坐标。布点约束作用于初始锚点，后续优化或 MD 允许原子移动。

### 按浓度自动选择缺陷区长度和缺陷数

带电极模式（默认）和 `geometry_mode="scattering_only"` 均可只填线密度 `defect_density`（Å⁻¹），省略 `l_def`、`length_angstrom` 和 `N_defects`。以下带电极示例适用于 ASE 构建的 (16,0) 和 (17,0) 管。

```python
temperatures = [300]
lammps_mode = "opt"
template = {"buffer_pl": 2, "release_uc": 0, "md_steps": 0}
CHIRAL_CONFIGS = [
    dict(m=m, n=0, defect_density=density, structures=["5775"],
         SW_direct="ax", SW_line=True, replicas=1)
    for m in (16, 17)
    for density in (0.0, 0.0782, 0.0469, 0.0230, 0.0156)
]
```

上例依次得到 1、3、5、9、13 个原胞的缺陷区，实际密度分别为 0、0.0782、0.0469、0.0261、0.0181 Å⁻¹。首个结构无缺陷，其余结构各有一个居中的 5775 锚点。

程序以实际单胞周期 `T` 计算 `N / (l_def × T)`，在目标密度的 ±20% 内先选最少缺陷数，再选最短整数原胞长度。电极与缓冲区随后添加，不计入密度。外部 `uc_file` 使用 POSCAR 中的轴向周期。零浓度对应一个无缺陷原胞，带电极时仍保留两侧电极和缓冲区。

自动长度模式固定使用 `same_count`，会忽略模板中的 `balanced_count`。单条配置请省略 `defect_count_mode` 或使用 `"same_count"`。必须精确指定原胞数时可直接使用 `l_def` 和 `N_defects`。

仅填浓度的纯 5775 结构同样支持三种 `SW_layout`。

```python
geometry_mode = "scattering_only"
CHIRAL_CONFIGS = [
    dict(m=16, n=2, defect_density=0.18, structures=["5775"], SW_direct="ax", replicas=1),
    dict(m=16, n=2, defect_density=0.18, structures=["5775"], SW_direct="ax", SW_line=True, replicas=1),
]
```

自动选长度时，纯散射区目录后缀为 `_random_<目标浓度>`、`_equidistant_<目标浓度>`（line）或 `_z_uniform_<目标浓度>`。带电极时在该后缀前增加 `_electrodes`，例如 `5775_SW_ax_L009_0.0261A-1_electrodes_equidistant_0.023`。其他缺陷类型及混合缺陷在自动选长度模式下仍按原规则等分。

每个 replica 的结构 seed 控制随机抽样。`defects.json` 的 `defect_log` 记录实际锚点，只有等分布局记录 `target_z_angstrom`。自动选长度的纯 5775 结构还会记录 `SW_layout` 和旋转前的 `bond_angle_deg`（在展开管面上从 +Z 朝周向测量，按 180° 等价）。

### 在 CPU 集群计算纯散射区能带

1. A 集群使用 `geometry_mode="scattering_only"` 和 `BATCH_PHASE="lammps"`。按现有方式传输 `transfer_manifest.json` 及其列出的文件。
2. 在 B 集群软件目录的 `input_files/cpu_cluster/band_gap/` 放一个电子结构 `.pth` 模型。计算节点的环境须能执行 `dpnegf run`，可在 B 的 `manage.sh` 设置 `CNT_BAND_GAP_SETUP` 为激活脚本的绝对路径并导出。CPU 数和分区等作业参数在该模板的 `run.sh` 中设置。
3. B 的 `batch.py` 设置 `lammps_device="cpu"` 和指向交付目录的 `data_root`。在 B 的 `manage.sh` 设置 `BATCH_PHASE="band_gap"`、`BATCH_SCHEDULER="slurm"` 后执行 `./manage.sh start`。直接调用入口的等价命令是 `python batch_generate.py --config batch.py --phase band_gap --scheduler slurm`。已分配的 CPU 节点也支持 `--scheduler local`。

每个 replica 的工作目录为 `band_gap/<末帧步号>/`，无步号时使用 `band_gap/final/`。末帧 XYZ 保留交付时的手性文件名（例如 `8_2.xyz`）。模型以模板中的原文件名创建软链接，B 集群计算节点须能读取链接目标。工作流在 XYZ 含 H 时将 `input.json` 的 `nel_atom["H"]` 设为 `1.0`，电荷及其余求解参数沿用模板。作业脚本读取工作目录中的模型和末帧，例如 `dpnegf run input.json -i ./electronic.pth -o output -stu ./8_2.xyz`。CLI 日志见 Slurm 标准输出、标准错误或本地 `band_gap.log`。含 H 的结构需要模型支持 H，当前模板求解器要求偶数电子。结果见 `output/results/gap.json` 和 `bands.csv`（同一 results 目录）。重启会接续已提交的 Slurm 作业并校验已完成结果。如需更换输入或重算失败样本，先确认旧作业已退出，再将相应的能带工作目录移出原位置并重新启动。

计算节点需要具备：

- Python 环境及仓库依赖（DPNEGF、DeePTB、PyTorch 等）；
- LAMMPS、MPI；
- 使用 Slurm 时可用的 `sbatch`、`squeue`、`scancel`；
- 与 `input_files/<device>_cluster/` 模板匹配的 `run.sh`、模型文件和输入文件。

`lammps_device` 同时决定当前集群的 LAMMPS 和 DPNEGF 输入目录：

| 配置 | LAMMPS 模板 | DPNEGF 模板 |
|---|---|---|
| `cpu` | `input_files/cpu_cluster/lammps/` | `input_files/cpu_cluster/dpnegf/` |
| `gpu`（默认） | `input_files/gpu_cluster/lammps/` | `input_files/gpu_cluster/dpnegf/` |

各目录分别放置本集群的 `run.sh`、输入模板和力场/模型文件。CPU LAMMPS
使用 `CH.airebo-m`，GPU LAMMPS 使用 `.pth`；两种集群的 DPNEGF 均需 `.pth`
模型。`lammps_mode="opt"` 需要对应集群的 `lammps/opt.lammps`，当前 CPU
目录尚未提供该文件，使用 CPU 优化前需补齐。脚本不会跨集群回退选择模板。

## 2. 批量运行（推荐）

批量参数写在 `batch.json` 或 `batch.py` 中。默认探测顺序是当前目录下的 `batch.py`、`batch.json`，也可以用 `--config` 显式指定。

### 最小示例

当前示例配置可直接检查：

```bash
python batch_generate.py --config batch.json --scheduler slurm --max-parallel 2
```

正式运行建议保存日志：

```bash
nohup python batch_generate.py \
  --config batch.json \
  --scheduler slurm \
  --max-parallel 20 \
  > batch_generate.out 2>&1 &
```

调试时可使用本地串行调度，或只打印命令：

```bash
python batch_generate.py --config batch.json --scheduler local --max-parallel 1
python batch_generate.py --config batch.json --scheduler slurm --max-parallel 2 --skip-conductance
```

`--max-parallel` 是同时运行的独立 workflow 数；Slurm 模式下每个 workflow 内部会按 LAMMPS、DPNEGF 阶段提交作业并等待阶段结束。所有 workflow 成功后，默认自动进行跨 replica 电导汇总；`--skip-conductance` 可跳过该步骤。

### 动态 GPU 资源池

把 `manage.sh` 和 `batch.py` 放在数据目录，确认 `WORKFLOW_DIR` 指向软件目录、`CNT_LAMMPS_CMD` 指向原来使用的 LAMMPS 程序。模板默认使用 LAMMPS 资源池，通常只需要调整卡数：

```bash
export BATCH_PHASE="lammps"
export BATCH_SCHEDULER="pool"
export BATCH_PARA=4
export BATCH_POOL_SETUP="$HOME/dpmd.sh"
export CNT_LAMMPS_CMD="/实际路径/lmp"
```

然后仍执行 `./manage.sh start`、`./manage.sh status` 和 `./manage.sh log`。manager 会等待 LAMMPS、结构转换和交付清单写入完成才报告完成；`status` 显示 pending/running/done/failed 的 replica 数。`stop` 沿用原语义，仅停止本地监控，不取消已提交的 Slurm worker；需要取消整个池时对提交日志中的 array ID 执行 `scancel <array-id>`。资源池支持 `BATCH_PHASE="lammps"`、`"dpnegf"`、`"all"`；其中 dpnegf 等待各 replica 计算结束，all 默认还会汇总电导。

仅计算 DPNEGF 时，在 `manage.sh` 中改为：

```bash
export BATCH_PHASE="dpnegf"
export BATCH_SCHEDULER="pool"
export BATCH_PARA=4
export BATCH_POOL_CPUS=6
export BATCH_POOL_SETUP="$HOME/dptb.sh"
```

仍执行 `./manage.sh start`。`dpnegf` 需要有效的 `transfer_manifest.json`，从 B 的批配置读取运行位置、集群选择及按手性设置的 `e_fermi` 和 `self_energy_cache`。`all` 将阶段改为 `all`，保留 `CNT_LAMMPS_CMD`；若原 LAMMPS `run.sh` 通过 `~/dpmd.sh` 加载 DeePMD 插件，应设置 `BATCH_POOL_SETUP="$HOME/dpmd.sh"`，并用 `CNT_DPTB_PYTHON=/实际DeePTB环境/bin/python` 指定求解器解释器。`BATCH_POOL_SETUP` 是 worker 启动时 source 的单个环境脚本，`CNT_DPTB_PYTHON` 只选择 DPNEGF 求解器的 Python；后者不代替求解器所需的共享库环境。pool 内部采用 local 执行入口，不再次 sbatch，也不执行两个模板 run.sh 中的环境加载。

三种阶段都由 `BATCH_PARA` 控制单卡 worker 数，`max_parallel` 不控制 pool 并发。B 阶段的结果可交给独立脚本读取。`all` 可用 `--skip-conductance` 跳过汇总。

修复失败任务并按原流程处理失败标记后，可运行 `BATCH_POOL_RETRY_FAILED=1 ./manage.sh start` 显式重提。已有数据目录中的 wrapper 需要补上上述配置，`WORKFLOW_DIR` 必须指向更新后的软件目录。

`pool` 模式一次提交一个 Slurm job array，其中有 `--para` 个单卡 worker。先获得 GPU 的 worker 立即开始处理 replica；后续 worker 获得 GPU 后加入同一队列。每个 worker 在它的 Slurm 时限内持续领取所选阶段的任务，每次只运行一个 replica，距时限不足五分钟时停止领取新任务。`lammps` 生成最终 FDF/XYZ 并累计发布清单；`dpnegf` 从 manifest 导入结构计算；`all` 在同一 worker 上完成一个 replica 的结构生成、LAMMPS、转换和 DPNEGF。`all` 默认在全部计算成功后统一汇总电导。`assemble` 的结构生成仍使用原调度方式，其清单可以用于 `dpnegf` pool。

直接复用已有的 `~/dpmd.sh`，无需新建 `pool_env.sh`。它会在计算节点启动 worker 时加载。默认每个 worker 使用 6 个 CPU 核、8 小时时限，并由 Slurm 选择默认分区。若默认分区没有 GPU，用 `sinfo -o '%P %G'` 查看可用的 GPU 分区，再在 `manage.sh` 中设置 `export BATCH_POOL_PARTITION="实际分区名"`。也可以通过 `BATCH_POOL_CPUS`、`BATCH_WORKER_TIME`、`BATCH_POOL_MEM` 调整其他资源。

在集群登录节点提交（提交命令所用 Python 也必须能在计算节点运行）：

```bash
export CNT_LAMMPS_CMD=/实际路径/lmp
python batch_generate.py --config batch.py --scheduler pool --phase lammps \
  --para 4 --worker-time 08:00:00 \
  --pool-cpus 6 --pool-mem 32G --pool-setup "$HOME/dpmd.sh"
python batch_generate.py --config batch.py --pool-status
```

每个 worker 的日志位于 `data_root/.cnt_gpu_pool/worker-<array-id>_<index>.out/.err`；每个 replica 的详细日志仍在其目录下的 `workflow.log`。仅 `lammps` 每完成一个 replica，worker 会在共享锁内更新 `transfer_manifest.json`，可沿用现有流程交付集群 B。所有任务处理结束后取消尚未开始的 array 元素。任务队列和进度保存在 `data_root/.cnt_gpu_pool/state.json`；不要手动编辑它，也不要对同一 `data_root` 同时运行其他批次。切换阶段要求旧 array 已退出，随后建立新阶段队列；旧阶段 done 不会视作新阶段完成，已有结果由相应执行入口校验复用。lammps 和 all 同阶段恢复要求批配置及任务列表一致。dpnegf 在每次启动时根据清单和磁盘 flag 重建队列。`dpnegf` 的 replica 日志为 `workflow.dpnegf.log`。

重新运行相同提交命令会跳过队列中已成功的 replica，并将上次作业中断时仍为 `running` 的任务重新排队。计算失败的任务需先按下文“失败任务重提”处理 leaf 的失败标记和原因，再加 `--pool-retry-failed` 重交。使用共享文件系统时，必须确认计算节点之间的 POSIX `flock` 可见；资源池依赖它保证任务只被一个 worker 领取。

在 `lammps` 阶段，若 `transfer_manifest.json` 被删除，或缺少队列中已完成的 replica，再次 `./manage.sh start` 会根据 `state.json` 中的 `done` 记录补建清单。恢复前会核对保存的 workflow 配置、LAMMPS 完成标记、最终 FDF/XYZ 和 UC 校验值，已完成的计算不会重跑。请保留 `.cnt_gpu_pool/state.json` 和各 replica 的结果文件；若配置变化或结果缺失/损坏，会明确报错，不能仅凭 `done` 状态重新发布。已有清单的校验失败仍会报错，不会覆盖其内容。

如果整个已完成 replica 目录（或其上层手性目录）被删除，而该任务仍在 `batch.py` 中，重新启动会将它从 `done` 改为 `pending`，移除清单中的对应旧条目，再重新生成计算。其他已完成且有效的结果继续复用。仅删除目录中的部分文件（例如 `workflow_config.json`）仍会报错，以免覆盖残留数据。这项恢复要求之前的资源池已退出；它不会将仍在批配置中的任务永久跳过。

### 配置字段

`batch.json` 的核心结构如下：

```json
{
  "template": {
    "r_max": 6.5,
    "md_steps": 50000,
    "defect_count_mode": "balanced_count",
    "save_self_energy": false,
    "self_energy_cache": {
      "use_saved": true,
      "save_path": "{data_root}/self_energy/{chirality}/"
    },
    "md_sampling": {"n_samples": 1}
  },
  "temperatures": [500],
  "lammps_mode": "opt",
  "base_structure_seed": 20260705,
  "base_lammps_seed": 23456789,
  "data_root": ".",
  "configs": [
    {
      "chirality": [5, 5],
      "length_angstrom": 10.0,
      "defect_density": 0.051210,
      "structures": ["5775"],
      "replicas": 20
    }
  ]
}
```

说明：

- `chirality`、`structures`、`replicas` 是每个配置的必需字段。可仅填 `defect_density` 自动选长度，也可从 `l_def` / `length_angstrom` 中选一个长度，搭配 `N_defects` / `defect_density` 中的一项。
- `buffer_pl` 是每侧缓冲层厚度，单位为 PL，可在每个 `configs` 配置中单独指定；省略时沿用按手性选择的默认值（金属管 2 PL，半导体管 4 PL）；
- `lammps_mode` 为 `opt`（结构优化）或 `md`（分子动力学）；
- `N_defects` 或 `defect_density` 可以设为 0，生成无缺陷管。指定长度并使用 `defect_density` 时，`defect_count_mode` 可设为 `same_count` 或 `balanced_count`。`same_count` 在密度为正时保持至少 1 个缺陷，`balanced_count` 在相邻两个整数间分配，使 replica 的平均密度逼近目标值。
- 电导模式由手性自动判断：`(m - n) % 3 == 0` 的金属管使用 `fermi`，其余半导体管使用 `band_edge_bias`；
- CPU/GPU 的 DPNEGF 输入同时按手性设置 `task_options.stru_options.compute_band_edges`：金属管为 `false`，半导体管为 `true`。
- `e_fermi`（eV）支持在 `template` 或单个 `configs` 项设置，单项优先；例如 `"e_fermi": 1.6892654299736023` 会覆写生成的 `input.json` 中 `task_options.e_fermi`。单项省略时继承 `template`；两处都省略或最终为 `None`（Python）/ `null`（JSON）时，删除该键以重新计算费米能级。单项显式 `None`/`null` 可取消公共固定值。允许零和负数，但必须为有限数值。普通建模及 assemble 均支持，直接使用 workflow 配置时规则相同。
- 新的带边/费米能级规则及 `e_fermi` 已纳入结果复用校验；旧版完成结果或费米能级不同的结果不能直接复用，应使用新的计算目录。
- 每个配置单独设置 `replicas`，不同长度可以使用不同 replica 数；
- 两个 base seed 分别控制缺陷结构和 LAMMPS 轨迹。相同配置的 replica 序号会得到稳定的 seed；
- `self_energy_cache.save_path` 支持 `{m}`、`{n}`、`{chirality}`、`{data_root}` 占位符。若多个 replica 共享自能，建议使用包含 `{data_root}` 的路径。

### 直接生成缺陷的随机种子

新批次默认使用 `seed_scheme = "random-v2"`，适用于带电极和纯散射区的 5775、MVH、DV 及混合缺陷。可在 `batch.py` 或 `batch.json` 顶层指定方案。拼装任务仍使用 `assemble-v2`。

先确定实际缺陷区长度 `l_def`（UC 数，不含电极和缓冲区）及该 replica 的实际 `N_defects`，再用 SHA-256 从版本、`base_structure_seed`、手性、实际长度、实际缺陷数、`structures` 列表、replica 编号和用途派生种子。保留列表顺序和重复项以匹配类型抽样。`balanced_count` 和仅给密度的自动定长任务还纳入目标密度。定长 `same_count` 与显式填写相同实际缺陷数等价。

| 字段 | 用途 |
| --- | --- |
| `placement_seed` | 位置或等分锚点选择，原有 `seed` 字段记录同一值 |
| `defect_type_seed` | 混合缺陷的类型抽取 |
| `orientation_seed` | 随机 SW 近邻键选择 |
| `azimuth_seed` | `z_uniform` 在既定 Z 层内重新抽取周向位置 |

任务排序、并发数、replica 总数和温度不参与派生。改变 `SW_direct` 可在相同初始锚点上比较方向，`line` 和 `z_uniform` 仍共用原始 Z 层。普通批次的 LAMMPS 种子仍为 `base_lammps_seed + replica`。独立脚本 `self_energy_generate.py` 的 v2 也按 replica 编号分配 LAMMPS 种子。

批任务在 `workflow_config.json` 和 `defects.json` 中记录方案、基础种子和各用途的整数种子，并将其纳入 NEGF provenance。重建时使用完整的 `workflow_config.json`。手写单次工作流可以指定 `seed_scheme="random-v2"`、`base_structure_seed` 和 `replica`（缺省 0，批任务从 1 开始）。未标版本的单次工作流沿用旧 `seed`。

**续跑旧批次**时在批配置顶层设置 `seed_scheme = "legacy"`，恢复 `base_structure_seed + replica`、原来的抽样顺序和旧配置哈希。独立自能脚本使用 `SEED_SCHEME = "legacy"` 恢复原全局任务序号。切换方案请使用新的 `data_root`，管线拒绝复用种子方案不匹配的结构。已发布的交付清单和 GPU pool 仍要求原配置保持不变。

### 使用结构优化后的 UC

批配置的 `template` 或单个 `configs` 项可以设置 `"uc_file": "uc_library/{chirality}/POSCAR"`（也支持 `{m}`、`{n}`）。路径相对批配置文件解析；未设置时继续由 ASE 生成 UC。文件须是单个、纯碳 CNT 原胞的 VASP5 POSCAR（元素行为 `C`）：CNT 轴沿正 z，轴向晶格向量不得倾斜，原子数应与所选手性的一 UC 一致；z 方向必须是实际周期，不能包含真空层。工作流从文件读取原子坐标和轴向晶格常数，统一用于扩胞、目标长度与密度换算、PL 划分以及电极原子范围。启动批次时会记录文件 SHA-256，运行期间若文件内容被改动则报错；外部 UC 的配置目录会带有哈希后缀，避免与 ASE 结构或其他 UC 混合。

仓库当前的 `batch.py` 在 `(8,2)` 的 `CHIRAL_CONFIGS` 项中设置 `"uc_file": "POSCAR"`，只生成这一手性的任务。它沿用原 `(12,3)` 的长度、缺陷数与 replica 网格，共 15 组配置、740 个 replica；运行前可直接修改 `batch.py` 缩小批量。根目录的 `POSCAR` 必须随配置一同保留。

推荐先独立建立和审核按手性组织的 UC 库，再让普通批次与 `self_energy_generate.py` 都引用同一文件。UC 库只描述优化后的结构和晶格常数；自能可按 UC 内容、电子温度 `ele_T`、模型、截断半径、能量网格等计算参数管理缓存。`save_path` 支持 `{chirality}`、`{uc_sha256}` 和 `{ele_T}` 等占位符，也接受用户指定的固定绝对路径；工作流不再强制路径包含哈希或电子温度，由用户负责确保缓存与当前电极结构和计算参数匹配。结构的 DFT 优化条件可记录在 UC 库旁的元数据中，不作为运行时的 `ele_T`。

### 长度、密度与缺陷数换算

ASE 模式下，手性 `(m,n)` 的轴向 UC 长度由下式确定；外部 UC 模式直接使用 POSCAR 的轴向晶格常数 `T`。随后两种模式使用同一套长度换算：

```text
T = 3 × 1.42 × sqrt(m² + mn + n²) / gcd(2m+n, 2n+m)  Å
l_def = max(1, floor(length_angstrom / T + 0.5))
L_actual = l_def × T
```

取整采用正数 half-up，即 `11.5 → 12`、`12.5 → 13`，不使用 Python 的银行家舍入。`same_count` 使用：

```text
N_defects = max(1, floor(defect_density × L_actual + 0.5))
```

当 `defect_density = 0` 时，`same_count` 和 `balanced_count` 均生成零缺陷。

`balanced_count` 令 `λ = defect_density × L_actual = q + f`。第 `i` 个 replica（从 1 开始）的缺陷数为：

```text
N_i = q + floor(i × f + 0.5) - floor((i-1) × f + 0.5)
```

因此任意前 `R` 个 replica 的缺陷总数都等于 `floor(R × λ + 0.5)`。增加 `replicas` 只追加新任务，不会改变已有 replica 的缺陷数或 seed。每个 `workflow_config.json` 会记录该 replica 的实际 `N_defects`、实际密度、目标密度和 ensemble 密度；`replica_conductance.csv` 也保留每个 replica 的实际缺陷数。

例如 `(5,5)`、目标长度 `10 Å`、目标密度 `0.051210 Å⁻¹` 会解析为 `l_def=4`、实际长度约 `9.838 Å`。20 个 replica 使用 `balanced_count` 时，10 个分配 0 个缺陷、10 个分配 1 个缺陷，ensemble 实际密度约为 `0.050823 Å⁻¹`；`same_count` 会让全部 replica 各有 1 个缺陷。

需要循环、条件或批量生成多个配置时，可使用 `batch.py`。它必须导出与 `batch.json` 相同的配置字段，具体格式和校验规则见 `stage/batch_config.py` 顶部说明。

## 3. 批量目录和输出

每个任务写入：

```text
<data_root>/<temperature>K/<m>_<n>/<defect_name>/replica_XXX/
├── lammps/
├── dpnegf/<md_step>/
├── workflow_config.json
└── workflow.log
```

缺陷目录名由结构类型、缺陷长度和密度组成，例如 `5775_L008_0.1016A-1`。批次根目录下的 `record.log` 记录每个 replica 的完成进度。DPNEGF 工作目录中的常见状态文件包括：

- `lammps_done.flag` / `lammps_failed.flag`；
- `dpnegf_done.flag` / `dpnegf_failed.flag`；
- `job_id.txt`、`slurm-<jobid>.out`、`slurm-<jobid>.err`；
- `output/negf.out.pth` 和电导结果文件。

任务参数以对应 replica 目录内的 `workflow_config.json` 为准。结果检查可运行：

```bash
./check.sh
```

## 4. 管理批处理进程

`manage_batch.sh` 适合让批量脚本在后台运行。它管理的是本地 Python 调度器，不会自动取消已经提交到 Slurm 的作业。

```bash
./manage_batch.sh start
./manage_batch.sh status
./manage_batch.sh log
./manage_batch.sh manager-log
./manage_batch.sh stop
./manage_batch.sh restart
```

日志文件包括 `batch_generate.log`、`batch_generate.log.prev` 和 `manage_batch.log`。批次成功或失败后调度器都会退出，不会自动重试。

## 5. 单个结构或已有数据的工作流

### 跨集群运行：A 完成 LAMMPS 与结构转换，B 运行 DPNEGF

两台集群使用同一版本的工作流代码，各数据目录放置自己的 `manage.sh`。
把 wrapper 的 `WORKFLOW_DIR` 改为本集群的软件路径。新 wrapper 默认
`BATCH_PHASE="lammps"`；旧 wrapper 未设置阶段时仍运行原来的完整流程。

集群 A 在 `manage.sh` 设置 `export BATCH_PHASE="lammps"`，保留原有
`batch.py`，然后执行 `./manage.sh start`。`status`、`log`、`stop`、
`restart` 的用法不变。A 每完成一个 replica 的 LAMMPS、末帧 FDF/XYZ 转换和
校验，就在 **batch.py 的 data_root** 原子更新累计的 `transfer_manifest.json`。
未完成或失败的 replica 不进入清单，不影响其他成功任务的交接；原始 dump 留在 A。
重启 A 时会校验并复用已发布任务，保留累计清单，不重新生成已发布结构。
已发布任务的配置和文件必须保持不变；改变批次参数导致已有任务不一致时，需使用新目录。

若 A 已配置用户自己的 `~/bscc_put.sh`，推荐直接调用仓库中的包装脚本：

```bash
chmod +x ./bscc_put_dpnegf.sh
./bscc_put_dpnegf.sh \
  /data/cnt_batch \
  /public5/home/t6s008517/cnt_batch/
```

包装脚本固定读取一次 `transfer_manifest.json` 快照，只整理该快照列出的
轻量文件，并校验临时包内文件的 SHA-256，然后一次调用 `~/bscc_put.sh` 上传。
A 在此期间可以继续计算、更新清单，新完成任务留待下次传输。账号、主机、端口和断点续传
配置继续由 `~/bscc_put.sh` 管理。第三个参数可指定其他上传脚本路径。

仅在 A 整批成功结束、不再写文件后，也可以手工执行以下 rsync（替换账号和目录）。
运行中分批交接应使用上面的包装脚本，避免复制未完成的 replica 或不匹配的清单：

```bash
rsync -a --prune-empty-dirs \
  --include='_transfer_assets/***' \
  --include='*/' \
  --include='workflow_config.json' \
  --include='STRUCT.fdf' \
  --include='*.xyz' \
  --include='transfer_manifest.json' \
  --exclude='*' \
  /data/cnt_batch/ user@cluster-b:/data/cnt_batch/
```

`_transfer_assets` 保存有外部 UC 引用时所需的实际 UC 文件。无需传输 dump、
模型链接、Slurm job ID、PID 或状态文件；B 的 wrapper 单独配置。

集群 B 的 `manage.sh` 设置：

```bash
export BATCH_PHASE="dpnegf"
```

在 B 的数据目录中放置 `batch.py` 或 `batch.json`，确保其中的 `data_root`
指向传输后的批次根目录（包含 `transfer_manifest.json`）。相对路径按批配置
文件所在目录解析。B 从该配置读取 `data_root`、`max_parallel` 和
`lammps_device`。在 B 的 `template` 中设置以下字段即可统一覆盖待计算 replica：

```python
template = {
    "e_fermi": None,
    "self_energy_cache": {"use_saved": True, "save_path": "{data_root}/cache/{chirality}/{ele_T}"},
}
```

`e_fermi` 填数值表示固定费米能级（eV），显式填 `None`（JSON 中为 `null`）表示由求解器重新计算。
`self_energy_cache` 整体覆盖，包含 `use_saved` 和 `save_path`。路径中的 `{data_root}` 使用 B 的目录，
手性、UC 和电极温度占位符按每个 replica 展开，相对路径按求解工作目录解析。
B 在求值后的批配置中按字段名查找 `e_fermi` 和 `self_energy_cache`，支持顶层变量、自定义嵌套字典、列表和 Python 元组中的字典。含 `m`、`n` 或 `chirality` 的条目及其子项按手性匹配；按手性键（例如 `"16_7"`）组织的字典同样适用。每个字段按 **B 的匹配手性 → B 的 template → B 的全局设置 → A 的交付值** 取值。同一层级、同一手性可重复相同值；出现冲突会报告两个定义的位置。有效值写入 `workflow_config.dpnegf.json`。
使用已有自能时须先在 B 准备匹配的缓存。
B 的 `input_files/<device>_cluster/dpnegf` 应配置本集群的模型、环境和 Slurm
脚本。随后仍然执行 `./manage.sh start`。并发沿用批配置中的 `max_parallel`
（未设置时默认 16）；直接运行时可用下方 `--max-parallel` 调整。

分批交接时，先上传当前快照，上传成功后在 B 执行 `./manage.sh start`。
B 每次启动只处理这一份清单，不自动监听新任务。等 B 本轮进程结束，再补传
下一份累计清单并再次执行 `./manage.sh start`。等上传完成后再启动 B。

B 的普通批调度和 GPU pool 均按每个 replica 的 flag 决定是否运行：

- 有 `dpnegf_failed.flag` 或 `dpnegf_submit_failed.flag` 时保留现场并跳过。其余待算任务继续执行，批次最终报告失败数或非零退出码。
- 有 `dpnegf_done.flag` 时实际读取 `output/negf.out.pth`。可读则跳过；缺失、空文件或读取失败则报告失败，等待手动处理。调度环境未安装 PyTorch 时，可将 `CNT_DPTB_PYTHON` 指向装有 PyTorch 的 Python。
- 等待已提交的 Slurm 作业。待算任务根据 B 收到的 `workflow_config.json` 和本机集群模式生成 `workflow_config.dpnegf.json`。自能缓存和费米能级按 B 的手性条目和模板设置覆盖。B 不比较清单文件哈希、旧配置、输入指纹或结果配置哈希。
- 需要重算时，确认作业已结束，手动清除该 leaf 的终态 flag 和旧提交记录（如 `dpnegf_submitted.flag`、`job_id.txt`），再启动。GPU pool 会从当前磁盘状态重建 B 队列。
- B 将各 replica 的结果留在其输出目录供独立脚本读取。单集群 `all` 保留原有结果校验和汇总行为。

对应的直接调用命令为：

```bash
python batch_generate.py --phase lammps --config batch.py --scheduler slurm
python batch_generate.py --phase dpnegf --config batch.py --scheduler slurm --max-parallel 16
```

若需要原来的完整流程，将 wrapper 的 `BATCH_PHASE` 设置为 `all`。

`run_multi.py` 会执行以下阶段：生成缺陷结构（eledefects）→ 运行 LAMMPS → dump 转 FDF/XYZ → 准备 DPNEGF → 运行 DPNEGF → 汇总电导。

对已有数据目录运行：

```bash
python run_multi.py --root ./data --scheduler slurm
```

常用选项：

```bash
python run_multi.py --root ./data --scheduler local
python run_multi.py --root ./data --skip-ele
python run_multi.py --root ./data --skip-dpnegf
python run_multi.py --root ./data --skip-conductance
python run_multi.py --root ./data --dry-run
python run_multi.py --root ./data --config ./config.json
```

`run.py` 是不包含最终跨 replica 汇总的单目录版本，参数与 `run_multi.py` 的基础选项相同：

```bash
python run.py --root ./data/500K/5_5/5775_L008_0.1016A-1/replica_001
```

`run.py` 只负责生成并执行单个目录的后处理流程；需要选择 `local` 或 `slurm` 调度方式时使用 `run_multi.py`。

## 6. 失败任务重提

已没有独立的 `resubmit_negf.py`，重提就是对同一根目录重新运行 `run_multi.py`（或由 `batch_generate.py` 重跑对应批次）：

```bash
python run_multi.py --root ./data/.../replica_XXX --config <对应 config.json> --scheduler slurm
```

`run_multi.py` 会跳过带 `dpnegf_done.flag` 且 provenance 一致的已完成 leaf，只处理未完成的目录。重提前应先查看对应目录的 `workflow.log`、`slurm-*.err` 和 `dpnegf_failed.flag` 确认失败原因，然后：

- DPNEGF 真正运行失败（存在 `dpnegf_failed.flag`）：确认作业已结束后，删除该 leaf 的 `dpnegf_failed.flag`、`dpnegf_submitted.flag` 和 `job_id.txt` 再重跑；仅删除 failed flag 会因旧提交记录而跳过重新提交；
- 上次 sbatch 提交阶段失败（存在 `dpnegf_submit_failed.flag`，无 `dpnegf_failed.flag`）：直接重跑即可重新提交；
- 修改了输入配置或模型：provenance hash 校验（P0-4）会阻止复用与新配置不一致的旧结果，需删除对应 `dpnegf_done.flag` 与 `output/` 后显式重算。

## 7. 常用维护命令

```bash
# 查看当前用户的 Slurm 作业
squeue -u "$USER"

# 按仓库提供的作业名取消作业
./cancel.sh

# 删除共享自能缓存（执行前确认路径）
./rm_self_energy.sh
```

不要让两个并发批次使用相同的 `data_root`，否则 replica 目录和 `record.log` 会相互覆盖。修改 Slurm 分区、GPU、CPU 或环境加载方式时，应同步修改相应的 `run.sh` 模板。

# POSCAR 模块拼接（搭积木）

独立批配置入口是 [`batch_assemble.py`](batch_assemble.py)。先把其中的完美模块和各缺陷模块路径改为自己准备的 POSCAR，然后在集群环境运行 `python batch_assemble.py --scheduler slurm`；本地预检可运行 `python -m unittest tests.test_assemble`。它调用现有 `batch_generate.py` / `run_multi.py` 调度和下游流程；原 `batch.py`、ASE 缺陷生成和外部单 UC 模式保持原样。配置中的 `md_steps = 0` 表示跳过 LAMMPS，直接从拼接 POSCAR 经 `sgeom` 进入 DPNEGF；设为正数则运行原有 LAMMPS MD 流程。

每个 `configs` 条目指定手性、完美模块 `perfect_module`（一个 UC）、缺陷模块 `defect_modules`（名称映射到 POSCAR 路径和占用 UC 数）、旋转角度 `rotation_angles_deg`、`replicas`，并分别选择长度和缺陷输入。每次放入一个缺陷模块计作一个缺陷。模块的轴向晶胞长度须等于声明的 UC 数乘以完美模块的轴向周期（容差 1e-5 Å）。

| 配置位置 | 字段 | 含义 |
|---|---|---|
| `configs[i]` | `length_angstrom` 或 `scatter_uc_count` | 二选一。目标长度单位为 Å，仅覆盖散射区。按完美模块周期取最近整数 UC，半个向上取整，最少 1 UC。 |
| `configs[i]` | `defect_density`、`defect_counts` 或 `total_defects` | 三选一。密度单位为 Å⁻¹，允许 0。也可显式给各类整数数量，或在类型均分模式下给固定总数。 |
| `template` 或 `configs[i]` | `defect_count_mode` | 作用于密度输入，条目优先。默认 `same_count` 对每根取相同整数，正密度至少 1 个。`balanced_count` 在相邻整数间分配，单根可为 0。 |
| `configs[i]` | `defect_mix_mode="balanced_count"` | 使用密度并提供多种模块时须开启。至少两种模块，占用 UC 数相同；单类型省略此字段。 |

**可复制的多类型配置**（POSCAR 路径按实际文件替换）：

```python
template = {"defect_count_mode": "balanced_count", "md_steps": 0}
configs = [{
    "chirality": [8, 2],
    "perfect_module": "./input_files/uc_POSCAR/8_2/POSCAR",
    "defect_modules": {"A": ("./modules/8_2/A_POSCAR", 1),
                       "B": ("./modules/8_2/B_POSCAR", 1)},
    "length_angstrom": 78.0,
    "defect_density": 0.03,
    "defect_mix_mode": "balanced_count",
    "rotation_angles_deg": [0],
    "replicas": 20,
}]
```

每根的期望总数为 `defect_density × 实际散射区 UC 数 × 完美模块周期`。开启两层平衡后，先按 replica 编号取整得到本根总数，再按模块名称排序，接着前一根轮换分配余数。以期望值 2.4 为例，前五根的总数为 2、3、2、3、2，两种模块各出现 6 次。增加 replicas 时，原编号的分配保持一致。预检会检查这批 replica 中缺陷模块占用的最大 UC 数。固定数量和类型时可选 `module_sequence`（`"perfect"` 表示完美模块）；跨 replica 平衡取整或启用类型均分时须省略手动序列。

两种或更多缺陷模块等比例混合时，可用 `"defect_mix_mode": "balanced_count"` 和 `"total_defects": 5` **替换** `defect_counts`。要求至少两种缺陷模块、占用 UC 数相同，且不能设置 `module_sequence`。按模块名称排序后均分，余数跨 replica 轮流分配。例如四种模块、总数 5 时，依次为 `(2,1,1,1)`、`(1,2,1,1)`、`(1,1,2,1)`、`(1,1,1,2)`；两种模块仍为 `(3,2)`、`(2,3)` 交替。每根总缺陷数固定，各种数量及任意 replica 前缀中的累计数量最多差 1，增加 replicas 不改变已有任务。总数允许为 0，也可以少于模块种类数。各 replica 的实际 `defect_counts` 写入 `workflow_config.json` 和 `assembly.json`。不设置该模式时，仍按原有 `defect_counts` 固定数量拼接。

assemble 的 `assemble-v2` 随机规则通过 SHA-256，从 `base_structure_seed`、`scatter_uc_count`、replica 编号（从 1 开始）及用途标签（`placement` / `rotation`）派生独立的排列和旋转种子。不同长度和不同 replica 使用不同随机流；同参数可复现，缺陷字典的书写顺序不影响排列。手动序列只固定排列，缺陷角度仍随机抽取。`workflow_config.json` 和 `assembly.json` 记录 `seed_scheme`、`placement_seed`、`rotation_seed`，并参与结果 provenance 校验。此规则会改变旧规则生成的结构；不同随机流仍可能偶然产生相同局部结构，不执行去重。LAMMPS 种子保持原规则。直接调用 `assemble.plan/build(config, seed)` 时，默认从给定 seed、散射区长度及 replica=0 派生种子；重建批任务请显式传入其记录的 `placement_seed`，构建时还需传入 `rotation_seed`。

完美 POSCAR 必须恰好包含一个对应手性的 UC。沿用原工作流的 `l_PL = floor(r_max / T) + 1`：每侧先取 2 PL 电极，再取 `buffer_pl` 个 PL 缓冲；省略 `buffer_pl` 时金属管为 2、半导体管为 4。LAMMPS 固定端沿用最内侧放开 1 UC 的规则。电极和缓冲均仅由完美 UC 重复构造。`assembly.json` 同时记录散射区 UC 数和由 POSCAR 晶胞长度得到的实际 Å 长度；线密度只以散射区实际 Å 长度计算。

所有模块需为轴沿正 z、横向晶胞相同、接口原子已配准的 C 或 C/H POSCAR；完美电极模块仅含 C。旋转只从 `rotation_angles_deg` 的离散列表抽取；列表必须包含 0，程序先检验完美模块在每个角度的原子配准，再检验缺陷模块在两端的接口原子与完美模块一致。不做优化、缺陷构造、裁剪或自动修复。实际序列、逐模块旋转角、长度、缺陷数和只按散射区计算的线密度写到每个 replica 的 `assembly.json`。已存在内容的 replica 目录会报错，避免覆盖计算结果。配置和 seed 不变时，序列及角度可复现。
