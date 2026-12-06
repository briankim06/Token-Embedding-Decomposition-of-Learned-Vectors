"""Smoke runs of the M3 commands on the real Gemma model (skipped if it is not cached)."""

import json

from lexdecomp import cli

CFG = "configs/neologism_gemma1b.yaml"


def test_m3_commands_smoke(tmp_path, gemma_model):
    common = ["--config", CFG, "--concept", "use-like", "--smoke", "--out-dir", str(tmp_path)]
    assert cli.main(["timecheck", *common]) == 0
    tc = json.loads((tmp_path / "timecheck/use-like-gemma-3-1b-it-smoke/metrics.json").read_text())
    assert tc["n_generations_timed"] == 8 and tc["n_steps_timed"] == 2
    assert {"projected_hours", "halve_training_set"} <= set(tc["projection"])

    assert cli.main(["gen-data", *common]) == 0
    gen_dir = tmp_path / "gen-data/use-like-gemma-3-1b-it-smoke"
    gen = json.loads((gen_dir / "metrics.json").read_text())
    assert gen["train"]["n_questions"] == 8 and gen["heldout"]["n_questions"] == 4
    assert "like_rate" in gen["teacher_gate"]
    rows = [json.loads(line) for line in (gen_dir / "train.jsonl").read_text().splitlines()]
    assert all(len(r["teacher_ids"]) <= 16 and len(r["default_ids"]) <= 16 for r in rows)

    code = cli.main(["train", *common, "--seed", "0"])
    can_train = gen["teacher_gate_passed"] and gen["train"]["n_kept"] and gen["heldout"]["n_kept"]
    assert code == (0 if can_train else 2)
    if not can_train:
        # Test-only: 16-token smoke responses rarely contain "like", so mark every smoke
        # pair as kept and the gate as passed (in tmp_path) to exercise the train path.
        for split in ("train", "heldout"):
            path = gen_dir / f"{split}.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            path.write_text("".join(json.dumps({**r, "kept": True}) + "\n" for r in rows))
        (gen_dir / "metrics.json").write_text(json.dumps({**gen, "teacher_gate_passed": True}))
        assert cli.main(["train", *common, "--seed", "0"]) == 0
    run = tmp_path / "neologism/use-like-gemma-3-1b-it-seed0-smoke"
    m = json.loads((run / "metrics.json").read_text())
    assert m["chosen_lr"] == 1e-3 and (run / "final_vector.npy").exists()
    assert m["lr_sweep"][0]["first_step_pref_arg_max_abs"] < 1e-3
    assert "like_rate" in m["training_gate"]
    assert 0 < m["delta_norm_over_init_norm"] and m["cos_final_init"] <= 1 + 1e-9
    heldout = (run / "neologism_heldout.jsonl").read_text().splitlines()
    assert len(heldout) == 4
