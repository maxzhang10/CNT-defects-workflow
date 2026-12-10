import json
import sys
from pathlib import Path

import numpy as np
import pytest
from ase.build import nanotube
from ase.io import read

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "stage")]
import batch_config
import batch_generate
import cnt_geometry
import defects
import ele_multi_defects_ele as generator
import run_multi
from negf_provenance import compute_negf_config_hash


def measured(atoms, i, j):
    """Measure the final Cartesian bond without using the selector."""
    a, b = atoms.positions[[i, j]]
    bond = b - a
    angle = np.degrees(np.arccos(abs(bond[2]) / np.linalg.norm(bond)))
    x, y = (a + b)[:2] / 2 - atoms.info["cnt_axis_xy"]
    return angle, np.sign((x * bond[1] - y * bond[0]) * bond[2])


@pytest.mark.parametrize("chirality", [(8, 0), (6, 6), (10, 3)])
@pytest.mark.parametrize("mode,extreme", [("ax", min), ("he", max)])
def test_actual_rotated_bonds_and_tie_break(chirality, mode, extreme):
    tube = nanotube(*chirality, length=4)
    tube.translate([8, -12, 0])
    cnt_geometry.set_reference_cyl(tube)
    # Sample both sublattices and both sides of the azimuth seam.
    z = tube.positions[:, 2]
    sites = np.flatnonzero((z > 1.5) & (z < z.max() - 1.5))
    tilts = []
    for i in sites[::max(1, len(sites) // 24)]:
        neighbors = defects.find_nearest(tube, i + 1)
        angles = [measured(defects.add_57(tube, i + 1, j + 1), i, j)[0]
                  for _, j in neighbors]
        result = defects.CNT_5775(tube, i + 1, SW_direct=mode)
        j, = [j for _, j in neighbors if not np.allclose(result.positions[j], tube.positions[j])]
        angle, tilt = measured(result, i, j)
        assert angle == pytest.approx(extreme(angles), abs=1e-6)
        if 1e-6 < angle < 90 - 1e-6:
            tilts.append(tilt)
    if (chirality, mode) in [((8, 0), "ax"), ((6, 6), "he")]:
        assert set(tilts) == {1}
    if chirality == (10, 3):
        assert len(set(tilts)) == 1


def test_mixed_types_do_not_depend_on_direction():
    tube = nanotube(6, 6, length=32)
    cnt_geometry.set_reference_cyl(tube)
    coords = [(0.3, z) for z in range(5, 75, 7)]
    logs = {}
    for mode in ("random", "ax", "he"):
        _, records = generator.multi_defects_ele(
            tube, coords, ["DV", "5775", "MVH"], seed=42, SW_direct=mode)
        logs[mode] = [r["type"] for r in records]
        assert set(logs[mode]) == {"DV", "5775", "MVH"}
        for r in records:
            if r["type"] != "5775":
                assert "neighbor_rank" not in r
            elif mode == "ax":
                assert r["rotated_angle_deg"] == pytest.approx(0, abs=1e-6)
            elif mode == "he":
                assert r["rotated_angle_deg"] > 50
                assert r["tilt_sign"] == 1
    assert logs["ax"] == logs["he"] == logs["random"]


@pytest.mark.parametrize("sw_line", [False, True])
def test_batch_modes_reach_density_only_poscar(tmp_path, monkeypatch, sw_line):
    entry = dict(m=16, n=2, structures=["5775"], defect_density=0.18, replicas=1, SW_line=sw_line)
    raw = dict(temperatures=[300], geometry_mode="scattering_only",
               template=dict(SW_direct="ax", md_steps=0),
               configs=[entry, dict(entry, SW_direct="he"), dict(entry, SW_direct="random")])
    batch = batch_config._validate_batch(raw, tmp_path / "batch.json")
    tasks = batch_generate.build_tasks(batch, tmp_path)
    assert len({t["run_root"] for t in tasks}) == 3
    for task, mode in zip(tasks, ["ax", "he", "random"], strict=True):
        config = batch_generate.make_task_config(task, batch)
        assert config.get("SW_direct", "random") == mode
        root = task["run_root"]
        root.mkdir(parents=True)
        path = root / "workflow_config.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        monkeypatch.setenv("CNT_CONFIG", str(path))
        monkeypatch.setenv("CNT_STRUCTURE_ROOT", str(root))
        generator.main()
        metadata = json.loads((root / "defects.json").read_text(encoding="utf-8"))
        assert metadata["SW_direct"] == mode
        assert metadata["SW_line"] is sw_line
        assert metadata["folder_name"] == task["folder_name"]
        result = read(root / "lammps/POSCAR")
        cnt_geometry.set_reference_cyl(result)
        records = metadata["defect_log"]
        assert len(records) > 1
        for r in records:
            angle, tilt = measured(result, r["index_when_created"] - 1, r["neighbor_index"] - 1)
            assert angle == pytest.approx(r["rotated_angle_deg"], abs=1e-5)
            assert tilt == r["tilt_sign"]
            if mode == "ax":
                assert angle < 30
            elif mode == "he":
                assert angle > 60
        if mode != "random":
            assert len({r["tilt_sign"] for r in records}) == 1


def test_direction_hash_and_validation(tmp_path):
    base = dict(structures=["5775"], seed=1)
    hashes = {mode: compute_negf_config_hash(dict(base, SW_direct=mode))
              for mode in ("random", "ax", "he")}
    assert len(set(hashes.values())) == 3
    assert hashes["random"] == compute_negf_config_hash(base)
    assert compute_negf_config_hash(dict(structures=["DV"], SW_direct="he")) == (
        compute_negf_config_hash(dict(structures=["DV"])))
    entry = dict(m=5, n=5, l_def=8, N_defects=2, structures=["5775"], replicas=1)
    for template, cfg in [({"SW_direct": "bad"}, entry), ({}, dict(entry, SW_direct=None))]:
        with pytest.raises(ValueError, match="SW_direct"):
            batch_config._validate_batch(dict(temperatures=[300], template=template, configs=[cfg]),
                                         tmp_path / "batch.json")


@pytest.mark.parametrize("previous", [None, "he"])
def test_resume_rejects_conflicting_direction(tmp_path, monkeypatch, previous):
    cfg = dict(chirality=[6, 6], geometry_mode="scattering_only", structures=["5775"],
               SW_direct="ax", l_def=8, N_defects=2, md_steps=0)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    (tmp_path / "lammps").mkdir()
    (tmp_path / "lammps/data.lmp").touch()
    saved = {"geometry_mode": "scattering_only"}
    if previous is not None:
        saved["SW_direct"] = previous
    (tmp_path / "defects.json").write_text(json.dumps(saved), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["run_multi.py", "--config", str(path),
                                      "--root", str(tmp_path), "--phase", "lammps"])
    with pytest.raises(ValueError, match="SW_direct"):
        run_multi.main()
