"""Command-line entry point: ``uv run lexdecomp <command> [--config ...] [--smoke]``.

M0 provides the skeleton only. Each command parses its arguments, loads and
resolves its config, and then reports which milestone implements it. No
command writes results until its milestone lands.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable

from lexdecomp.runs import apply_smoke, load_config

EXIT_NOT_IMPLEMENTED = 3

# command -> (help text, milestone that implements it)
COMMANDS: dict[str, tuple[str, str]] = {
    "synthetic": ("Synthetic sparse-recovery experiment (RQ1)", "M2"),
    "nulls": ("Null-baseline FVE bands", "M2"),
    "gen-data": ("Generate teacher/default responses for a concept", "M3"),
    "train": ("Train one neologism vector", "M3"),
    "decompose": ("Decompose a trained neologism vector", "M4"),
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

    for name in ("synthetic", "nulls"):
        add(name).add_argument("--config", required=True)
    for name in ("gen-data", "plugin"):
        p = add(name)
        p.add_argument("--config", required=True)
        p.add_argument("--concept", required=True)
    p = add("train")
    p.add_argument("--config", required=True)
    p.add_argument("--concept", required=True)
    p.add_argument("--seed", type=int, default=0)
    p = add("decompose")
    p.add_argument("--run", required=True, help="results/neologism/<run_id>")
    p.add_argument("--method", choices=("mp", "omp"), default="omp")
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


HANDLERS: dict[str, Callable[[argparse.Namespace], int]] = {
    name: _not_implemented for name in COMMANDS
}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return HANDLERS[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
