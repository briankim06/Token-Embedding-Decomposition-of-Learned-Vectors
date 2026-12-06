"""M0 scaffold tests: CLI skeleton, configs, and the results contract."""

import json
from pathlib import Path

import pytest
import yaml

from lexdecomp import cli
from lexdecomp.runs import REPO_ROOT, apply_smoke, load_config, write_run_files

CONFIGS = sorted((REPO_ROOT / "configs").glob("*.yaml"))


def test_configs_exist():
    names = {p.name for p in CONFIGS}
    for expected in (
        "synthetic.yaml",
        "nulls.yaml",
        "concepts.yaml",
        "neologism_gemma1b.yaml",
        "plugin.yaml",
        "steering_gpt2.yaml",
    ):
        assert expected in names


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_configs_parse(path):
    cfg = load_config(path)
    assert isinstance(cfg, dict) and cfg


def test_apply_smoke_merges_and_flags():
    cfg = {"a": 1, "b": {"x": 1, "y": 2}, "smoke": {"a": 2, "b": {"y": 3}}}
    out = apply_smoke(cfg)
    assert out == {"a": 2, "b": {"x": 1, "y": 3}, "is_smoke": True}
    assert "smoke" in cfg  # input untouched


@pytest.mark.parametrize("command", list(cli.COMMANDS))
def test_every_command_has_help(command, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main([command, "--help"])
    assert exc.value.code == 0
    assert "--smoke" in capsys.readouterr().out


def test_stub_reports_not_implemented(capsys):
    code = cli.main(
        ["gen-data", "--config", "configs/neologism_gemma1b.yaml", "--concept", "x", "--smoke"]
    )
    assert code == cli.EXIT_NOT_IMPLEMENTED
    assert "not implemented" in capsys.readouterr().err


def test_write_run_files_deterministic(tmp_path: Path):
    cfg = {"seed": 0, "b": [1, 2]}
    meta = {"seed": 0, "z": 1, "a": 2}
    metrics = {"fve": [0.1, 0.2], "a": 1}
    for name in ("r1", "r2"):
        d = tmp_path / name
        d.mkdir()
        write_run_files(d, cfg, meta, metrics)
    assert (tmp_path / "r1/metrics.json").read_text() == (tmp_path / "r2/metrics.json").read_text()
    assert json.loads((tmp_path / "r1/metrics.json").read_text()) == metrics
    assert yaml.safe_load((tmp_path / "r1/config.yaml").read_text()) == cfg
