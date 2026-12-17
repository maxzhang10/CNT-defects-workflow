"""Seed contracts for direct CNT generation, independent of LAMMPS and Slurm."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "stage")]
import batch_generate as bg
import cnt_geometry as geometry
import ele_multi_defects_ele as gen
from negf_provenance import compute_negf_config_hash
import random_seeds as rs
import run_multi
import self_energy_generate as se


def expand(root, entries, **options):
    raw = dict(temperatures=[300], base_structure_seed=20261111, base_lammps_seed=123,
               template=dict(md_steps=0, buffer_pl=2), configs=entries)
    batch = bg.bc._validate_batch({**raw, **options}, root / "batch.json")
    return [bg.make_task_config(t, batch) for t in bg.build_tasks(batch, root)]


ENTRY = dict(m=16, n=0, structures=["5775"], l_def=12, N_defects=4, replicas=1)


def test_sha256_streams_and_physical_identity(tmp_path):
    cfg, = expand(tmp_path, [ENTRY])
    assert cfg["seed_scheme"] == "random-v2"
    assert cfg["seed"] == cfg["placement_seed"] == (
        112360137769855183975786755673321040585189452133194396919010410292382101826550)
    assert cfg["lammps_seed"] == 124
    streams = []
    for change in ({}, {"m": 17}, {"n": 1}, {"l_def": 13}, {"N_defects": 3},
                   {"structures": ["MVH"]}, {"structures": ["DV", "5775"]},
                   {"structures": ["DV", "DV", "5775"]}, {"replicas": 2}):
        other = expand(tmp_path, [{**ENTRY, **change}])[-1]
        streams.extend(other[key] for key in rs.STREAM_KEYS)
    changed, = expand(tmp_path, [ENTRY], base_structure_seed=20261112)
    streams.extend(changed[key] for key in rs.STREAM_KEYS)
    assert len(set(streams)) == len(streams)


@pytest.mark.parametrize("mode", ["with_electrodes", "scattering_only"])
def test_batch_order_parallelism_and_growth_preserve_actual_structures(tmp_path, monkeypatch, mode):
    entries = [ENTRY, dict(ENTRY, structures=["MVH"]), dict(ENTRY, structures=["5775", "DV", "MVH"])]
    initial = expand(tmp_path, entries, max_parallel=1, geometry_mode=mode)
    grown = expand(tmp_path, [dict(e, replicas=3) for e in reversed(entries)],
                   max_parallel=48, geometry_mode=mode)
    by_root = {c["structure_root"]: c for c in grown}
    monkeypatch.setattr(gen.lammps_io, "prepare_lammps_inputs", lambda **kw: None)

    def generate(cfg):
        root = Path(cfg["structure_root"])
        root.mkdir(parents=True, exist_ok=True)
        path = root / "workflow_config.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        monkeypatch.setenv("CNT_CONFIG", str(path))
        monkeypatch.setenv("CNT_STRUCTURE_ROOT", str(root))
        gen.main()
        saved = json.loads((root / "defects.json").read_text(encoding="utf-8"))
        assert rs.seed_fields(saved) == rs.seed_fields(cfg)
        assert [r["type"] for r in saved["defect_log"]] == np.random.default_rng(
            cfg["defect_type_seed"]).choice(cfg["structures"], size=cfg["N_defects"]).tolist()
        return saved, (root / "lammps/POSCAR").read_bytes()

    for cfg in initial:
        enlarged = by_root[cfg["structure_root"]]
        assert bg.matches_saved_config(cfg, enlarged, allow_extension=True)
        assert not bg.matches_saved_config(cfg, dict(enlarged, seed=42), allow_extension=True)
        assert compute_negf_config_hash(cfg) == compute_negf_config_hash(enlarged)
        assert generate(cfg) == generate(enlarged)


def test_balanced_count_uses_actual_counts_and_preserves_prefix(tmp_path):
    entry = dict(m=16, n=0, structures=["MVH"], l_def=12, defect_density=0.025,
                 defect_count_mode="balanced_count", replicas=6)
    initial = expand(tmp_path, [entry])
    grown = expand(tmp_path, [dict(entry, replicas=12)])
    assert {c["N_defects"] for c in initial} == {1, 2}
    for i, cfg in enumerate(initial, 1):
        count = bg.bc.balanced_defect_count(cfg["expected_defects_per_replica"], i)
        expected = rs.derive_seeds(20261111, 16, 0, 12, count, ["MVH"], i, target_density=0.025)
        assert rs.seed_fields(cfg) == rs.seed_fields(grown[i-1]) == expected
        assert bg.matches_saved_config(cfg, grown[i-1], allow_extension=True)
    other = expand(tmp_path, [dict(entry, defect_density=0.026)])[0]
    assert initial[0]["N_defects"] == other["N_defects"]
    assert initial[0]["seed"] != other["seed"]


def test_legacy_config_and_provenance(tmp_path):
    path = tmp_path / "batch.py"
    path.write_text(f'temperatures=[300]\nseed_scheme="legacy"\nconfigs=[{ENTRY!r}]', encoding="utf-8")
    batch = bg.bc.load(path)
    task, = bg.build_tasks(batch, tmp_path)
    legacy = bg.make_task_config(task, batch)
    assert legacy["seed"] == 20260706
    assert not (set(rs.SEED_KEYS) - {"seed"}) & legacy.keys()
    assert compute_negf_config_hash(legacy) == compute_negf_config_hash(dict(legacy, seed_scheme="legacy"))
    new, = expand(tmp_path, [ENTRY])
    assert not bg.matches_saved_config(legacy, new)
    original = compute_negf_config_hash(new)
    for key in rs.STREAM_KEYS:
        changed = dict(new, **{key: new[key] + 1})
        assert compute_negf_config_hash(changed) != original
        with pytest.raises(ValueError, match=key):
            rs.resolve_config(changed)
    with pytest.raises(ValueError, match="seed_scheme"):
        expand(tmp_path, [ENTRY], seed_scheme="typo")


def test_resume_rejects_mismatched_or_missing_streams(tmp_path, monkeypatch):
    config, = expand(tmp_path, [ENTRY])
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    (tmp_path / "lammps").mkdir()
    (tmp_path / "lammps/data.lmp").touch()
    monkeypatch.setattr(sys, "argv", ["run_multi.py", "--config", str(path), "--root", str(tmp_path),
                                      "--phase", "lammps", "--dry-run"])
    for saved, key in [({"seed": 20261112}, "seed_scheme"),
                       (dict(rs.seed_fields(config), orientation_seed=42), "orientation_seed")]:
        (tmp_path / "defects.json").write_text(json.dumps(saved), encoding="utf-8")
        with pytest.raises(ValueError, match=key):
            run_multi.main()
    with pytest.raises(ValueError, match="seed_scheme"):
        rs.check_resume({"seed": 20261112}, rs.seed_fields(config))


def test_self_energy_seeds_match_batch_and_support_old_task_index(tmp_path, monkeypatch):
    monkeypatch.setattr(se, "CHIRAL_CONFIGS", [ENTRY, dict(ENTRY, m=17)])
    monkeypatch.setattr(se, "BASE_STRUCTURE_SEED", 20261111)
    tasks = se.build_tasks(tmp_path, geometry, 2)
    for task in tasks:
        config = se.make_task_config(task)
        assert rs.resolve_config(config) == config
        expected = expand(tmp_path, [dict(ENTRY, m=task["m"], replicas=2)])[task["replica"] - 1]
        assert rs.seed_fields(config) == rs.seed_fields(expected)
    monkeypatch.setattr(se, "SEED_SCHEME", "legacy")
    assert [t["seed"] for t in se.build_tasks(tmp_path, geometry, 2)] == list(range(20261112, 20261116))


def test_random_position_and_sw_distributions(monkeypatch):
    # One anchor per replica avoids bias from other defects' exclusion zones.
    # (8,2) has three distinct SW angles. Use actual snapped positions and bonds.
    monkeypatch.setattr(gen.L, "info", lambda *_: None)
    units = 8
    tube = geometry.clean_cnt_by_shift_wrap_anchor(geometry.build_unit_cnt(8, 2)) * (1, 1, units)
    geometry.set_reference_cyl(tube)
    period = tube.cell[2, 2]
    records = []
    for replica in range(1, 1537):
        seeds = rs.derive_seeds(20261111, 8, 2, units, 1, ["5775"], replica)
        coords, _ = gen.generate_defect_coords(
            tube, 1, period / units, 1, units, 8, 2, seed=seeds["placement_seed"], scattering_only=True)
        _, (record,) = gen.multi_defects_ele(tube, coords, ["5775"], seed=seeds["defect_type_seed"],
                                             orientation_seed=seeds["orientation_seed"])
        records.append(record)
    theta = np.array([r["theta"] for r in records])
    z = (np.array([r["z"] for r in records]) - 1.42) / (period - 2.84)
    labels = np.array([r["sw_orientation"] for r in records])
    assert 0 <= z.min() <= z.max() <= 1
    for values, bounds in [(theta, (-np.pi, np.pi)), (z, (0, 1))]:
        bins, _ = np.histogram(values, bins=8, range=bounds)
        assert np.all(np.abs(bins - len(records) / 8) < 60)
    for label in ("ax", "mid", "he"):
        mask = labels == label
        assert abs(mask.mean() - 1/3) < 0.05
        assert abs(z[mask].mean() - 0.5) < 0.06
        assert abs(np.exp(1j * theta[mask]).mean()) < 0.15
