"""Smoke runs of the M3 commands on the real Gemma model (skipped if it is not cached)."""

import json

import pytest
import yaml

from lexdecomp import cli
from lexdecomp.neologism import pipeline

CFG = "configs/neologism_gemma1b.yaml"


def test_slug_keeps_v1_names_and_adds_the_teacher():
    """Amendment 2: runs with a teacher block get their own directories; v1 names stay."""
    cfg = {"model_id": "google/gemma-3-1b-it"}
    assert pipeline._slug(cfg, "use-like") == "use-like-gemma-3-1b-it"
    assert pipeline._slug(cfg, "use-like", 0) == "use-like-gemma-3-1b-it-seed0"
    assert pipeline._slug({**cfg, "teacher": None}, "use-like") == "use-like-gemma-3-1b-it"
    t = {**cfg, "teacher": {"model_id": "google/gemma-3-4b-it"}}
    assert pipeline._slug(t, "use-like") == "use-like-gemma-3-1b-it-teacher-gemma-3-4b-it"
    assert (
        pipeline._slug({**t, "is_smoke": True}, "short-text", 0)
        == "short-text-gemma-3-1b-it-teacher-gemma-3-4b-it-seed0-smoke"
    )


def test_teacher_tokenizer_must_share_the_student_vocabulary():
    class Tok:
        def __init__(self, vocab):
            self.vocab = vocab

        def get_vocab(self):
            return self.vocab

    pipeline._check_same_vocab(Tok({"a": 0, "b": 1}), Tok({"b": 1, "a": 0}))
    with pytest.raises(ValueError):
        pipeline._check_same_vocab(Tok({"a": 0, "b": 1}), Tok({"a": 0, "c": 1}))
    with pytest.raises(ValueError):
        pipeline._check_same_vocab(Tok({"a": 0, "b": 1}), Tok({"a": 1, "b": 0}))


def test_the_config_names_the_amendment_2_teacher():
    cfg = yaml.safe_load(open(CFG))
    assert cfg["teacher"]["model_id"] == "google/gemma-3-4b-it"
    assert len(cfg["teacher"]["revision"]) == 40 and cfg["teacher"]["dtype"] == "float32"
    assert cfg["model_id"] == "google/gemma-3-1b-it"  # the student is unchanged
    assert cfg["smoke"]["teacher"] is None  # smoke runs never load the 4B model
    # Amendment 2 fixes the data size: the 4-hour halving rule is waived.
    assert cfg["n_train_questions"] == 500 and cfg["timecheck"]["halve_if_over_limit"] is False


def _timecheck_file(root, over_limit, hours):
    cfg = {"model_id": "google/gemma-3-1b-it", "n_train_questions": 500}
    path = root / "timecheck" / pipeline._slug(cfg, "use-like") / "metrics.json"
    path.parent.mkdir(parents=True)
    proj = {"over_limit": over_limit, "projected_hours": hours, "limit_hours": 4.0}
    path.write_text(json.dumps({"projection": proj}))
    return cfg


def test_training_set_is_halved_when_the_projection_is_over_the_limit(tmp_path):
    cfg = _timecheck_file(tmp_path, over_limit=True, hours=5.0)
    out = pipeline._apply_timecheck({**cfg, "timecheck": {}}, "use-like", tmp_path)
    assert out["n_train_questions"] == 250 and out["training_set_halved"] is True
    assert out["timecheck_result"] == {
        "projected_hours": 5.0,
        "limit_hours": 4.0,
        "over_limit": True,
        "halving_waived": False,
    }


def test_waiver_keeps_every_training_question_and_records_the_projection(tmp_path):
    """Decision 2026-12-06: Amendment 2 fixes the data size, so the 4-hour rule is waived."""
    cfg = _timecheck_file(tmp_path, over_limit=True, hours=5.0)
    waived = {**cfg, "timecheck": {"halve_if_over_limit": False}}
    out = pipeline._apply_timecheck(waived, "use-like", tmp_path)
    assert out["n_train_questions"] == 500 and out["training_set_halved"] is False
    assert out["timecheck_result"]["halving_waived"] is True
    assert out["timecheck_result"]["projected_hours"] == 5.0


def test_no_waiver_is_recorded_when_the_projection_is_under_the_limit(tmp_path):
    cfg = _timecheck_file(tmp_path, over_limit=False, hours=3.0)
    waived = {**cfg, "timecheck": {"halve_if_over_limit": False}}
    out = pipeline._apply_timecheck(waived, "use-like", tmp_path)
    assert out["n_train_questions"] == 500 and out["training_set_halved"] is False
    assert out["timecheck_result"]["halving_waived"] is False


def test_gen_data_needs_a_time_check_first(tmp_path):
    cfg = {"model_id": "google/gemma-3-1b-it", "n_train_questions": 500, "timecheck": {}}
    with pytest.raises(FileNotFoundError):
        pipeline._apply_timecheck(cfg, "use-like", tmp_path)


def test_teacher_gate_smoke_touches_heldout_questions_only(tmp_path, gemma_model):
    """Amendment 2 step 1: the teacher gate alone, with no training data generated."""
    common = ["--config", CFG, "--concept", "use-like", "--smoke", "--out-dir", str(tmp_path)]
    assert cli.main(["teacher-gate", *common]) == 0
    run = tmp_path / "teacher-gate/use-like-gemma-3-1b-it-smoke"
    m = json.loads((run / "metrics.json").read_text())
    assert m["heldout"]["n_questions"] == 4 and "train" not in m
    assert "like_rate" in m["teacher_gate"] and isinstance(m["teacher_gate_passed"], bool)
    assert m["teacher_model_id"] == "google/gemma-3-1b-it"  # smoke: the student teaches itself
    assert len((run / "heldout.jsonl").read_text().splitlines()) == 4
    assert not (run / "train.jsonl").exists()
    assert [p.name for p in tmp_path.iterdir()] == ["teacher-gate"]


def test_teacher_block_runs_go_to_their_own_directories(tmp_path, gemma_model):
    """The teacher path, with the 1B model standing in for the 4B teacher."""
    cfg = yaml.safe_load(open(CFG))
    cfg["teacher"] = {k: cfg[k] for k in ("model_id", "revision", "dtype")}
    del cfg["smoke"]["teacher"]  # keep the teacher block in the smoke run
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "out"
    common = ["--config", str(path), "--concept", "short-text", "--smoke", "--out-dir", str(out)]
    slug = "short-text-gemma-3-1b-it-teacher-gemma-3-1b-it-smoke"

    assert cli.main(["teacher-gate", *common]) == 0
    gate = json.loads((out / "teacher-gate" / slug / "metrics.json").read_text())
    assert gate["teacher_model_id"] == cfg["model_id"]
    assert gate["teacher_revision"] == cfg["revision"]

    # gen-data reuses the cached held-out teacher responses, so its gate is the same.
    assert cli.main(["gen-data", *common]) == 0
    gen = json.loads((out / "gen-data" / slug / "metrics.json").read_text())
    assert gen["teacher_gate"] == gate["teacher_gate"] and gen["heldout"] == gate["heldout"]
    assert gen["teacher_model_id"] == cfg["model_id"]
    rows = [(out / d / slug / "heldout.jsonl").read_text() for d in ("teacher-gate", "gen-data")]
    assert rows[0] == rows[1]

    assert cli.main(["timecheck", *common]) == 0
    tc = json.loads((out / "timecheck" / slug / "metrics.json").read_text())
    assert tc["sec_per_teacher_generation"] > 0 and tc["teacher_model_id"] == cfg["model_id"]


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

    # The exploratory diagnostic reads the run and changes nothing in it.
    before = (run / "metrics.json").read_text()
    assert cli.main(["diagnose", "--run", str(run)]) == 0
    assert (run / "metrics.json").read_text() == before
    d = json.loads((tmp_path / "exploratory-diagnostic" / run.name / "metrics.json").read_text())
    assert d["exploratory"] is True and d["label"].startswith("exploratory")
    a, b, c = d["a_margin_split"], d["b_like_probability"], d["c_sampling"]
    assert a["n_pairs"] == m["n_heldout_pairs"]
    assert a["mean_chosen_part"] + a["mean_rejected_part"] == pytest.approx(
        a["mean_margin_change"], abs=1e-6
    )
    assert a["heldout_loss_recomputed"] == pytest.approx(m["chosen_heldout_loss"], abs=1e-3)
    assert {"init", "trained", "n_positions", "like_token_strings"} <= set(b)
    assert b["n_positions"] <= b["verifier_like_count"] + 1
    assert c["temperature"] == 1.0 and c["samples_per_question"] == 1
    assert c["trained_vector"]["n_responses"] == c["default_prompt"]["n_responses"] == 4
    sampled = (tmp_path / "exploratory-diagnostic" / run.name / "sampled.jsonl").read_text()
    assert len(sampled.splitlines()) == 4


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
