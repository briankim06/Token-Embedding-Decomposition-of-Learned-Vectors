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
    assert (run / "final_vector.npy").exists()
    # Amendment 1: the smoke grid is [1e-3]; it grows while the best rate is the largest.
    tried = [s["lr"] for s in m["lr_sweep"]]
    assert m["lr_grid_base"] == [1e-3] and tried == [1e-3, *m["lr_grid_added"]]
    assert m["lr_grid_added"] == [3e-2, 1e-1][: len(m["lr_grid_added"])]
    assert m["chosen_lr"] in tried
    assert m["chosen_lr_is_largest_tried"] == (m["chosen_lr"] == max(tried))
    if m["chosen_lr_is_largest_tried"]:
        assert tried == [1e-3, 3e-2, 1e-1]  # the grid ended at its edge
    for s in m["lr_sweep"]:
        assert 1 <= s["epochs_run"] <= m["max_epochs"] == 2
        assert len(s["heldout_loss_per_epoch"]) == s["epochs_run"]
        assert s["heldout_loss"] == min(s["heldout_loss_per_epoch"])
        assert s["heldout_loss_per_epoch"][s["best_epoch"] - 1] == s["heldout_loss"]
    assert m["chosen_heldout_loss"] == min(s["heldout_loss"] for s in m["lr_sweep"])
    assert m["lr_sweep"][0]["first_step_pref_arg_max_abs"] < 1e-3
    assert "like_rate" in m["training_gate"]
    assert 0 < m["delta_norm_over_init_norm"] and m["cos_final_init"] <= 1 + 1e-9
    heldout = (run / "neologism_heldout.jsonl").read_text().splitlines()
    assert len(heldout) == 4


def test_short_text_gen_data_smoke(tmp_path, gemma_model):
    """The word_count filter and the capped-response teacher gate run through gen-data."""
    common = ["--config", CFG, "--concept", "short-text", "--smoke", "--out-dir", str(tmp_path)]
    assert cli.main(["gen-data", *common]) == 0
    gen_dir = tmp_path / "gen-data/short-text-gemma-3-1b-it-smoke"
    gen = json.loads((gen_dir / "metrics.json").read_text())
    assert gen["teacher_gate"]["word_count"]["rule"] == "teacher_mean <= 0.5 * default_mean"
    for split, n in (("train", 8), ("heldout", 4)):
        rows = [json.loads(line) for line in (gen_dir / f"{split}.jsonl").read_text().splitlines()]
        kept = [
            2 * r["teacher_scores"]["word_count"] <= r["default_scores"]["word_count"] for r in rows
        ]
        assert [r["kept"] for r in rows] == kept
        assert gen[split]["n_kept"] == sum(kept) and gen[split]["share_kept"] == sum(kept) / n
        assert 0 <= gen[split]["default_hit_cap"] <= n
