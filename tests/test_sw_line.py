"""SW placement and automatic defect-region sizing with electrodes."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from ase.io import read

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "stage")]
import batch_config
import batch_generate
import cnt_geometry as geometry
import ele_multi_defects_ele as generator
import fdf2xyz
import run_multi
import self_energy_generate
from negf_provenance import compute_negf_config_hash


def generate(monkeypatch, config):
    # Exercise the real geometry and both exporters without a cluster potential.
    monkeypatch.setattr(generator.lammps_io, "prepare_lammps_inputs", lambda **kw: None)
    root = Path(config["structure_root"])
    root.mkdir(parents=True, exist_ok=True)
    path = root / "workflow_config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setenv("CNT_CONFIG", str(path))
    monkeypatch.setenv("CNT_STRUCTURE_ROOT", str(root))
    generator.main()
    return (json.loads((root / "defects.json").read_text(encoding="utf-8")),
            read(root / "lammps/POSCAR"))


@pytest.mark.parametrize("scheme", ["legacy", "random-v2"])
@pytest.mark.parametrize("m,n,auto,mode", [
    (16, 0, False, "with_electrodes"),
    (17, 0, True, "with_electrodes"),
    (8, 2, False, "with_electrodes"),
    (8, 2, False, "scattering_only"),
])
def test_fully_random_sw_replica_log(tmp_path, monkeypatch, capsys, m, n, auto, mode, scheme):
    size = dict(defect_density=0.18) if auto else dict(l_def=12, N_defects=8 if n else 4)
    entry = dict(m=m, n=n, structures=["5775"], replicas=1, **size)
    raw = dict(temperatures=[300], base_structure_seed=41, geometry_mode=mode, seed_scheme=scheme,
               template=dict(md_steps=0, buffer_pl=2), configs=[entry])
    batch = batch_config._validate_batch(raw, tmp_path / "batch.py")
    task, = batch_generate.build_tasks(batch, tmp_path)
    config = batch_generate.make_task_config(task, batch)
    meta, atoms = generate(monkeypatch, config)
    assert meta["SW_direct"] == meta["SW_layout"] == "random"
    records = meta["defect_log"]
    assert len(records) == config["N_defects"] > 1
    if scheme == "legacy":
        rng = np.random.default_rng(42 if auto else np.random.SeedSequence(42).spawn(1)[0])
    else:
        rng = np.random.default_rng(config["orientation_seed"])
    assert [r["neighbor_rank"] for r in records] == rng.integers(3, size=len(records)).tolist()

    def logged_bonds():
        return [line.split("#", 1)[1] for line in capsys.readouterr().out.splitlines()
                if "sw_orientation=" in line]

    lines = logged_bonds()
    assert len(lines) == len(records)
    if n:
        assert {r["sw_orientation"] for r in records} == {"ax", "mid", "he"}
    else:
        assert all(r["sw_orientation"] != "mid" for r in records)
    for record, line in zip(records, lines):
        i, j = record["index_when_created"] - 1, record["neighbor_index"] - 1
        bond = atoms.positions[j] - atoms.positions[i]
        angle = np.degrees(np.arccos(abs(bond[2]) / np.linalg.norm(bond)))
        assert record["rotated_angle_deg"] == pytest.approx(angle, abs=1e-5)
        # (8,2) gives approximately 19, 41 and 79 degrees, zigzag gives 30 and 90.
        expected = "ax" if angle < 31 else "mid" if angle < 60 else "he"
        assert record["sw_orientation"] == expected
        assert line.startswith(f"{record['no']:02d} type=5775")
        assert line.endswith(f"sw_orientation={expected}, rotated_angle_deg={record['rotated_angle_deg']:.6f}")

    root = task["run_root"]
    monkeypatch.setattr(sys, "argv", ["run_multi.py", "--config", str(root / "workflow_config.json"),
                                     "--root", str(root), "--phase", "lammps", "--dry-run"])
    run_multi.main()
    assert logged_bonds() == lines


@pytest.mark.parametrize("m", [16, 17])
@pytest.mark.parametrize("auto", [False, True])
def test_electrode_sweep_centers_and_pristine_leads(tmp_path, monkeypatch, m, auto):
    sizes = [(1, 0), (3, 1), (5, 1), (9, 1), (13, 1)]
    densities = [0.0, 0.0782, 0.0469, 0.0230, 0.0156]
    raw = dict(temperatures=[300], lammps_mode="opt", base_structure_seed=20261111,
               template=dict(buffer_pl=2, release_uc=0, md_steps=0, defect_count_mode="balanced_count"),
               configs=[dict(m=m, n=0, structures=["5775"], SW_line=True, SW_direct="ax", replicas=1,
                             **(dict(defect_density=density) if auto else dict(l_def=units, N_defects=count)))
                        for (units, count), density in zip(sizes, densities)])
    batch = batch_config._validate_batch(raw, tmp_path / "batch.py")
    tasks = batch_generate.build_tasks(batch, tmp_path)
    unit = geometry.clean_cnt_by_shift_wrap_anchor(geometry.build_unit_cnt(m, 0, vacuum=50.0))
    for task, target, (units, count) in zip(tasks, densities, sizes, strict=True):
        cfg = batch_generate.make_task_config(task, batch)
        assert (cfg["l_def"], cfg["N_defects"]) == (units, count)
        assert cfg["defect_count_mode"] == "same_count"
        assert cfg["SW_line"] and cfg["SW_direct"] == "ax"
        meta, atoms = generate(monkeypatch, cfg)
        density = count / (units * 4.26)
        assert meta["actual_density_A_inv"] == pytest.approx(density)
        prefix = "5775_SW_ax" if auto else "5775_SW_ax_line"
        suffix = f"_electrodes_equidistant_{target}" if auto else ""
        assert meta["folder_name"] == task["folder_name"] == f"{prefix}_L{units:03d}_{density:.4f}A-1{suffix}"
        if auto:
            assert cfg["target_defect_density_A_inv"] == meta["target_defect_density_A_inv"] == target
            assert abs(density - target) <= 0.2 * target
        assert meta["SW_line"] is True
        # Two lead PLs plus two buffer PLs, each PL two (m,0) unit cells.
        pristine = unit * (1, 1, 16 + units)
        np.testing.assert_allclose(atoms.cell, pristine.cell)
        assert meta["z_start_angstrom"] == pytest.approx(8 * 4.26)
        changed = np.flatnonzero(np.linalg.norm(atoms.positions - pristine.positions, axis=1) > 1e-7)
        if units == 1:
            assert not len(changed)
            assert meta["target_z_angstrom"] == meta["defect_log"] == []
            continue
        record, = meta["defect_log"]
        center = atoms.cell[2, 2] / 2
        assert meta["target_z_angstrom"] == pytest.approx([center])
        assert record["z"] == pytest.approx(center)
        assert record["rotated_angle_deg"] == pytest.approx(30, abs=0.05)
        assert record["tilt_sign"] == 1
        assert set(changed) == {record["index_when_created"] - 1, record["neighbor_index"] - 1}
        assert all(8 * len(unit) <= i < (8 + units) * len(unit) for i in changed)


@pytest.mark.parametrize("line", [False, True])
def test_electrode_density_only_single_and_batch_match(tmp_path, monkeypatch, line):
    entry = dict(m=16, n=2, structures=["5775"], defect_density=0.18, replicas=1,
                 SW_line=line, SW_direct="he", buffer_pl=3)
    raw = dict(temperatures=[300], template=dict(md_steps=0), configs=[entry])
    batch = batch_config._validate_batch(raw, tmp_path / "batch.py")
    task, = batch_generate.build_tasks(batch, tmp_path)
    cfg = batch_generate.make_task_config(task, batch)
    expected, atoms = generate(monkeypatch, cfg)
    assert cfg["N_defects"] > 1
    assert cfg["defect_layout"] == ("equidistant" if line else "random")
    assert expected["SW_line"] is line and expected["SW_direct"] == "he"
    assert ("target_z_angstrom" in expected) == line
    start = 5 * task["l_PL"] * task["T"]
    length = task["T"] * cfg["l_def"]
    assert atoms.cell[2, 2] == pytest.approx(2 * start + length)
    for r in expected["defect_log"]:
        assert start + 1.42 <= r["z"] <= start + length - 1.42
        assert r["rotated_angle_deg"] > 60
    if line:
        targets = start + length * np.arange(1, cfg["N_defects"] + 1) / (cfg["N_defects"] + 1)
        np.testing.assert_allclose(expected["target_z_angstrom"], targets)
    single = dict(entry, chirality=[16, 2], temperature=300, r_max=6.5, lammps_seed=1,
                  md_steps=0, seed_scheme="random-v2", base_structure_seed=batch["base_structure_seed"],
                  replica=1, structure_root=str(tmp_path / "single"))
    meta, result = generate(monkeypatch, single)
    assert meta == expected
    np.testing.assert_allclose(result.positions, atoms.positions)
    converted = fdf2xyz.load_config(tmp_path / "single/workflow_config.json")
    assert (converted["l_def"], converted["N_defects"]) == (cfg["l_def"], cfg["N_defects"])
    assert converted["defect_layout"] == cfg["defect_layout"]


def test_electrode_density_external_uc_and_self_energy(tmp_path, monkeypatch):
    path = ROOT / "input_files/uc_POSCAR/8_2/POSCAR"
    period = batch_config.read_poscar_metadata(path)["length_angstrom"]
    entry = dict(m=8, n=2, uc_file=str(path), defect_density=1 / (3 * period * 1.2),
                 structures=["5775"], SW_line=True, replicas=1)
    raw = dict(temperatures=[300], lammps_mode="opt", configs=[entry])
    batch = batch_config._validate_batch(raw, tmp_path / "batch.py")
    task, = batch_generate.build_tasks(batch, tmp_path)
    cfg = batch_generate.make_task_config(task, batch)
    assert (cfg["l_def"], cfg["N_defects"]) == (3, 1)
    meta, atoms = generate(monkeypatch, cfg)
    assert meta["length_angstrom"] == pytest.approx(3 * period)
    assert meta["folder_name"] == task["folder_name"]
    assert atoms.cell[2, 2] == pytest.approx(task["length"] * period)
    monkeypatch.setattr(self_energy_generate, "CHIRAL_CONFIGS", [entry])
    other, = self_energy_generate.build_tasks(tmp_path, geometry, 1)
    other_cfg = self_energy_generate.make_task_config(other)
    for key in ("l_def", "N_defects", "SW_line", "defect_layout", "target_defect_density_A_inv"):
        assert other_cfg[key] == cfg[key]
    assert other["folder_name"] == task["folder_name"]


def test_density_only_resume_checks_target_even_if_length_matches(tmp_path, monkeypatch):
    cfg = dict(chirality=[16, 0], defect_density=0.023, structures=["5775"], SW_line=True,
               r_max=6.5, buffer_pl=2, release_uc=0, md_steps=0, lammps_seed=1, temperature=300,
               structure_root=str(tmp_path))
    meta, _ = generate(monkeypatch, cfg)
    assert meta["l_def"] == 9
    cfg["defect_density"] = 0.0231
    assert batch_config.resolve_scattering_config(cfg)["l_def"] == 9
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["run_multi.py", "--config", str(path),
                                      "--root", str(tmp_path), "--phase", "lammps"])
    with pytest.raises(ValueError, match="目标浓度"):
        run_multi.main()


@pytest.mark.parametrize("mode", ["with_electrodes", "scattering_only"])
@pytest.mark.parametrize("length", [dict(l_def=12), dict(length_angstrom=51.12)])
@pytest.mark.parametrize("count", [dict(N_defects=3), dict(defect_density=3 / 51.12)])
def test_line_multi_defects_and_override(tmp_path, monkeypatch, mode, length, count):
    entry = dict(m=16, n=0, structures=["5775"], replicas=1, **length, **count)
    raw = dict(temperatures=[300], geometry_mode=mode,
               template=dict(SW_line=True, buffer_pl=3, release_uc=1, md_steps=0,
                             defect_angle_range_deg=[330, 390]),
               configs=[entry, dict(entry, SW_line=False)])
    batch = batch_config._validate_batch(raw, tmp_path / "batch.json")
    tasks = batch_generate.build_tasks(batch, tmp_path)
    line, random = [batch_generate.make_task_config(t, batch) for t in tasks]
    assert line["SW_line"] and not random.get("SW_line", False)
    assert "_line_L012_" in tasks[0]["folder_name"] and "_line_" not in tasks[1]["folder_name"]
    assert compute_negf_config_hash(line) != compute_negf_config_hash(random)
    assert compute_negf_config_hash(random) == compute_negf_config_hash(dict(random, SW_line=False))
    meta, _ = generate(monkeypatch, line)
    start = 0 if mode == "scattering_only" else 10 * 4.26
    targets = start + np.arange(1, 4) * 3 * 4.26
    assert meta["z_start_angstrom"] == pytest.approx(start)
    np.testing.assert_allclose(meta["target_z_angstrom"], targets)
    np.testing.assert_allclose([r["z"] for r in meta["defect_log"]], targets)
    angles = np.array([r["theta"] for r in meta["defect_log"]])
    assert np.ptp(angles) < 1e-8
    assert np.all(np.abs(np.degrees(angles)) <= 30 + 1e-8)


def test_leads_do_not_connect_the_two_scattering_boundaries():
    from ase import Atoms

    # Only the two sites inside the 8 Å defect region are eligible. Their
    # separation is 5 Å with leads, but only 3 Å across a periodic boundary.
    tube = Atoms("C4", positions=[[-2, 0, 8], [2, 0, 11.5], [2, 0, 16.5], [-2, 0, 20]])
    geometry.set_reference_cyl(tube)
    args = (tube, 2, 8, [0, 360], 1.42, 4.26, 42)
    coords, indices = generator.equidistant_defect_coords(*args, z_start=10, periodic_z=False)
    assert indices == [2, 3]
    assert [z for _, z in coords] == [11.5, 16.5]
    with pytest.raises(ValueError, match="间距"):
        generator.equidistant_defect_coords(*args, z_start=10, periodic_z=True)


def test_fixed_line_scope_and_resume(tmp_path, monkeypatch):
    cfg = dict(chirality=[16, 0], l_def=5, N_defects=1, structures=["5775"],
               r_max=6.5, buffer_pl=2, release_uc=0, md_steps=0, SW_line=True)
    for structures in (["DV"], ["5775", "DV"]):
        mixed = dict(cfg, structures=structures)
        assert compute_negf_config_hash(mixed) == compute_negf_config_hash(dict(mixed, SW_line=False))
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    (tmp_path / "lammps").mkdir()
    (tmp_path / "lammps/data.lmp").touch()
    (tmp_path / "defects.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["run_multi.py", "--config", str(path),
                                      "--root", str(tmp_path), "--phase", "lammps"])
    with pytest.raises(ValueError, match="SW_line"):
        run_multi.main()


@pytest.mark.parametrize("scheme,base", [("legacy", 41), ("random-v2", 42)])
@pytest.mark.parametrize("mode", ["with_electrodes", "scattering_only"])
@pytest.mark.parametrize("auto", [False, True])
def test_z_uniform_preserves_actual_line_layers(tmp_path, monkeypatch, mode, auto, scheme, base):
    size = dict(defect_density=0.18) if auto else dict(l_def=12, N_defects=4)
    entry = dict(m=16, n=2 if auto else 0, structures=["5775"], replicas=1, **size)
    raw = dict(geometry_mode=mode, temperatures=[300], base_structure_seed=base, seed_scheme=scheme,
               template=dict(md_steps=0, SW_layout="z_uniform", SW_direct="ax"),
               configs=[dict(entry, SW_line=True), entry, dict(entry, SW_layout="random")])
    batch = batch_config._validate_batch(raw, tmp_path / "batch.py")
    tasks = batch_generate.build_tasks(batch, tmp_path)
    line, uniform, random = [batch_generate.make_task_config(t, batch) for t in tasks]
    assert len({t["run_root"] for t in tasks}) == 3
    assert len({compute_negf_config_hash(c) for c in (line, uniform, random)}) == 3
    assert uniform["SW_layout"] == "z_uniform"
    assert "z_uniform" in tasks[1]["folder_name"]
    baseline, _ = generate(monkeypatch, line)
    meta, atoms = generate(monkeypatch, uniform)
    assert meta["folder_name"] == tasks[1]["folder_name"]
    assert meta["SW_layout"] == "z_uniform"
    assert baseline["target_z_angstrom"] == meta["target_z_angstrom"]
    before, after = baseline["defect_log"], meta["defect_log"]
    z = np.array([r["z"] for r in after])
    np.testing.assert_allclose(z, [r["z"] for r in before], rtol=0, atol=1e-9)
    assert any(a["index_when_created"] != b["index_when_created"] for a, b in zip(before, after))
    assert np.ptp([r["theta"] for r in after]) > 0.5
    assert all(r["rotated_angle_deg"] < 31 for r in after)
    repeated, again = generate(monkeypatch, uniform)
    assert repeated == meta
    np.testing.assert_allclose(again.positions, atoms.positions)
    # A change in bond direction must not affect the placement stream.
    other, _ = generate(monkeypatch, dict(uniform, SW_direct="he"))
    assert [r["index_when_created"] for r in other["defect_log"]] == [
        r["index_when_created"] for r in after]


def test_z_uniform_range_seed_and_minimum_spacing():
    tube = geometry.clean_cnt_by_shift_wrap_anchor(geometry.build_unit_cnt(16, 0)) * (1, 1, 12)
    geometry.set_reference_cyl(tube)
    args = (tube, 4, tube.cell[2, 2], [310, 410], 1.42, 4.26)
    samples = set()
    for seed in range(6):
        coords, indices = generator.equidistant_defect_coords(*args, seed, randomize_theta=True)
        samples.add(tuple(indices))
        assert all((np.degrees(theta) - 310) % 360 <= 100 for theta, _ in coords)
    assert len(samples) > 1

    # In this dense case some original Z gaps are shorter than the surface
    # distance threshold. Reassigning angles must still respect both constraints.
    tube = geometry.clean_cnt_by_shift_wrap_anchor(geometry.build_unit_cnt(16, 2))
    geometry.set_reference_cyl(tube)
    length = tube.cell[2, 2]
    args = (tube, 6, length, [0, 360], 1.42, 4.26, 42)
    line, _ = generator.equidistant_defect_coords(*args)
    uniform, _ = generator.equidistant_defect_coords(*args, randomize_theta=True)
    np.testing.assert_allclose(np.diff(np.array(line)[:, 1]), np.diff(np.array(uniform)[:, 1]), atol=1e-9)
    for i, coord in enumerate(uniform):
        assert generator.far_enough_from_existing(coord, uniform[:i], 4.26 - 1e-9, length)


def test_layout_compatibility_and_conflicts(tmp_path, monkeypatch):
    entry = dict(m=16, n=0, l_def=12, N_defects=3, structures=["5775"], replicas=1)
    for legacy, layout in ((True, "line"), (False, "random")):
        old = dict(entry, SW_line=legacy)
        new = dict(entry, SW_layout=layout)
        assert compute_negf_config_hash(old) == compute_negf_config_hash(new)
    for invalid in (dict(SW_layout="typo"), dict(SW_layout=None),
                    dict(SW_layout="z_uniform", SW_line=True)):
        with pytest.raises(ValueError, match="SW_layout"):
            batch_config.validate_config_entry(dict(entry, **invalid), 0, tmp_path / "batch.json")
    raw = dict(temperatures=[300], template=dict(SW_line=True, md_steps=0),
               configs=[dict(entry, SW_layout="z_uniform")])
    batch = batch_config._validate_batch(raw, tmp_path / "batch.json")
    task, = batch_generate.build_tasks(batch, tmp_path)
    cfg = batch_generate.make_task_config(task, batch)
    assert cfg["SW_layout"] == "z_uniform"
    assert "SW_line" not in cfg
    generate(monkeypatch, cfg)
    root = task["run_root"]
    path = root / "other_config.json"
    path.write_text(json.dumps(dict(cfg, SW_layout="line")), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["run_multi.py", "--config", str(path),
                                      "--root", str(root), "--phase", "lammps"])
    with pytest.raises(ValueError, match="SW_layout"):
        run_multi.main()
