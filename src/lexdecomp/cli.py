"""Command-line entry point: ``uv run lexdecomp <command> [--config ...] [--smoke]``.

Commands whose milestone has not landed load and resolve their config, then exit
with code 3 and write nothing.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable

from lexdecomp.runs import apply_smoke, load_config

EXIT_NOT_IMPLEMENTED = 3

# command -> (help text, milestone that implements it)
COMMANDS: dict[str, tuple[str, str]] = {
    "dictionary": ("Build token dictionaries; write drop counts and dropped-token lists", "M2"),
    "duplicates": ("Near-duplicate atoms and noiseless recovery misses (needs synthetic)", "M2"),
    "synthetic": ("Synthetic sparse-recovery experiment (RQ1)", "M2"),
    "nulls": ("Null-baseline FVE bands", "M2"),
    "timecheck": ("Time 20 generations and 20 training steps; project MVP M3 hours", "M3"),
    "teacher-gate": ("Teacher gate on the held-out questions only (no training data)", "M3"),
    "gen-data": ("Generate teacher/default responses for a concept", "M3"),
    "train": ("Train one neologism vector", "M3"),
    "decompose": (
        "Decompose a trained neologism vector's delta; compare with the null bands",
        "M4",
    ),
    "diagnose": ("Exploratory loss-versus-behavior diagnostic on a trained vector", "M3"),
    "plugin": ("Plug-in behavioral evaluation", "M4"),
    "figures": ("Build every figure and table from results/", "M5"),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lexdecomp", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=COMMANDS[name][0])
        p.add_argument("--smoke", action="store_true", help="shrink all sizes (< 2 minutes)")
        return p

    for name in ("dictionary", "synthetic", "nulls", "duplicates"):
        p = add(name)
        p.add_argument("--config", required=True)
        p.add_argument("--model", help="run only this model_id from the config's dictionaries")
        p.add_argument("--out-dir", help="results root (default: results/)")
    for name in ("timecheck", "teacher-gate", "gen-data", "train", "plugin"):
        p = add(name)
        p.add_argument("--config", required=True)
        p.add_argument("--concept", required=True)
        if name != "plugin":
            p.add_argument("--out-dir", help="results root (default: results/)")
    sub.choices["train"].add_argument("--seed", type=int, default=0)
    p = add("decompose")
    p.add_argument("--run", required=True, help="results/neologism/<run_id>")
    p.add_argument("--method", choices=("mp", "omp"), default="omp")
    p.add_argument("--config", default="configs/nulls.yaml", help="dictionary and null settings")
    p.add_argument(
        "--exploratory",
        action="store_true",
        help="allow a run that failed its training gate; the output is labelled exploratory",
    )
    p.add_argument("--out-dir", help="results root (default: results/)")
    p = add("diagnose")
    p.add_argument("--run", required=True, help="results/neologism/<run_id>")
    p.add_argument("--out-dir", help="results root (default: the root that holds the run)")
    add("figures")
    return parser


def _not_implemented(args: argparse.Namespace) -> int:
    if getattr(args, "config", None):
        cfg = load_config(args.config)
        if args.smoke:
            cfg = apply_smoke(cfg)
    milestone = COMMANDS[args.command][1]
    print(
        f"lexdecomp {args.command}: not implemented yet (lands in {milestone}). "
        "No results were written.",
        file=sys.stderr,
    )
    return EXIT_NOT_IMPLEMENTED


def _experiment(args: argparse.Namespace) -> int:
    from lexdecomp.experiments import main_experiment

    cfg = load_config(args.config)
    if args.smoke:
        cfg = apply_smoke(cfg)
    return main_experiment(args.command, cfg, args.model, args.out_dir)


def _neologism(args: argparse.Namespace) -> int:
    from lexdecomp.neologism.pipeline import main_neologism

    cfg = load_config(args.config)
    if args.smoke:
        cfg = apply_smoke(cfg)
    seed = getattr(args, "seed", 0)
    return main_neologism(args.command, cfg, args.concept, seed, args.out_dir)


def _decompose(args: argparse.Namespace) -> int:
    from pathlib import Path

    from lexdecomp.decompose import run_decompose
    from lexdecomp.runs import RESULTS_DIR

    cfg = load_config(args.config)
    if args.smoke:
        cfg = apply_smoke(cfg)
    root = Path(args.out_dir) if args.out_dir else RESULTS_DIR
    try:
        out = run_decompose(Path(args.run), args.method, cfg, root, args.exploratory)
    except ValueError as err:
        print(f"lexdecomp decompose: {err}", file=sys.stderr)
        return 2
    print(f"wrote {out}")
    return 0


def _diagnose(args: argparse.Namespace) -> int:
    from pathlib import Path

    from lexdecomp.neologism.diagnostic import run_diagnostic

    print(f"wrote {run_diagnostic(Path(args.run), args.out_dir)}")
    return 0


HANDLERS: dict[str, Callable[[argparse.Namespace], int]] = (
    {name: _not_implemented for name in COMMANDS}
    | {name: _experiment for name in ("dictionary", "synthetic", "nulls", "duplicates")}
    | {name: _neologism for name in ("timecheck", "teacher-gate", "gen-data", "train")}
    | {"decompose": _decompose, "diagnose": _diagnose}
)


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    args = build_parser().parse_args(argv)
    return HANDLERS[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
