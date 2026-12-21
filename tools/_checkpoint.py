"""Common command-line options for probes that replay saved policies."""

from __future__ import annotations

import argparse


def add_checkpoint_arguments(
    parser: argparse.ArgumentParser, *, required: bool = False
) -> None:
    parser.add_argument("--model", required=required, help="SB3 checkpoint (.zip)")
    parser.add_argument(
        "--vec-normalize",
        help="normalizer (.pkl) saved with --model (inferred from the run if omitted)",
    )
    parser.add_argument(
        "--algo",
        help="algorithm recorded by the run (required outside a run directory)",
    )
    parser.add_argument(
        "--allow-legacy",
        action="store_true",
        help="allow a trusted historical checkpoint without binding metadata, "
        "including an external model with explicit --algo and --vec-normalize",
    )
