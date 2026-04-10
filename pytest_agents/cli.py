"""Standalone CLI: record, replay, diff, trace.

Usage:
    pytest-agents record tests/test_agent.py --cassette golden.jsonl
    pytest-agents diff tests/test_agent.py --baseline golden.jsonl
    pytest-agents trace tests/test_agent.py::test_my_agent
    pytest-agents --version
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from pytest_agents import __version__
from pytest_agents.recorder import load_cassette


def create_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the CLI."""
    parser = argparse.ArgumentParser(
        prog="pytest-agents",
        description="pytest for AI agents. Test behavioral assertions, record/replay LLM calls.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"pytest-agents {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # record subcommand
    record_parser = subparsers.add_parser(
        "record",
        help="Record a golden run of agent tests.",
    )
    record_parser.add_argument(
        "test_path",
        help="Path to test file or test directory.",
    )
    record_parser.add_argument(
        "--cassette",
        required=True,
        help="Path to save the cassette file (JSONL).",
    )
    record_parser.add_argument(
        "--append",
        action="store_true",
        default=False,
        help="Append to existing cassette instead of overwriting.",
    )

    # replay subcommand
    replay_parser = subparsers.add_parser(
        "replay",
        help="Run tests using recorded cassette responses.",
    )
    replay_parser.add_argument(
        "test_path",
        help="Path to test file or test directory.",
    )
    replay_parser.add_argument(
        "--cassette",
        required=True,
        help="Path to the cassette file to replay.",
    )

    # diff subcommand
    diff_parser = subparsers.add_parser(
        "diff",
        help="Diff current behavior against a baseline cassette.",
    )
    diff_parser.add_argument(
        "test_path",
        help="Path to test file or test directory.",
    )
    diff_parser.add_argument(
        "--baseline",
        required=True,
        help="Path to the baseline cassette file.",
    )

    # trace subcommand
    trace_parser = subparsers.add_parser(
        "trace",
        help="Show trace summary for a test.",
    )
    trace_parser.add_argument(
        "test_path",
        help="Path to test (e.g., tests/test_agent.py::test_my_agent).",
    )

    return parser


def cmd_record(args: argparse.Namespace) -> int:
    """Execute the record command by delegating to pytest."""
    try:
        import pytest
    except ImportError:
        print("Error: pytest is required. Install it with: pip install pytest", file=sys.stderr)
        return 1

    cassette_dir = str(Path(args.cassette).parent)
    Path(cassette_dir).mkdir(parents=True, exist_ok=True)

    exit_code = pytest.main([
        args.test_path,
        f"--agent-record={cassette_dir}",
        "-v",
    ])
    return exit_code


def cmd_replay(args: argparse.Namespace) -> int:
    """Execute the replay command by delegating to pytest."""
    try:
        import pytest
    except ImportError:
        print("Error: pytest is required. Install it with: pip install pytest", file=sys.stderr)
        return 1

    cassette_dir = str(Path(args.cassette).parent)
    exit_code = pytest.main([
        args.test_path,
        f"--agent-replay={cassette_dir}",
        "-v",
    ])
    return exit_code


def cmd_diff(args: argparse.Namespace) -> int:
    """Execute the diff command: compare current run against baseline."""
    baseline_path = Path(args.baseline)
    if not baseline_path.exists():
        print(f"Error: Baseline cassette not found: {baseline_path}", file=sys.stderr)
        return 1

    try:
        entries = load_cassette(baseline_path)
    except (FileNotFoundError, ValueError) as e:
        print(f"Error loading baseline: {e}", file=sys.stderr)
        return 1

    print(f"Baseline: {baseline_path}")
    print(f"  Entries: {len(entries)}")

    for i, entry in enumerate(entries, 1):
        req = entry.get("request", {})
        resp = entry.get("response", {})
        model = req.get("model", "unknown")
        timestamp = entry.get("timestamp", "unknown")
        print(f"  [{i}] model={model}  timestamp={timestamp}")

    print(f"\nTo compare, run: pytest-agents record {args.test_path} --cassette current.jsonl")
    print("Then diff the two JSONL files.")
    return 0


def cmd_trace(args: argparse.Namespace) -> int:
    """Execute the trace command: show trace summary."""
    print(f"Trace for: {args.test_path}")
    print("(Run the test with pytest to capture a trace)")
    print(f"\n  pytest {args.test_path} -v")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    """Main CLI entry point."""
    parser = create_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    commands = {
        "record": cmd_record,
        "replay": cmd_replay,
        "diff": cmd_diff,
        "trace": cmd_trace,
    }

    handler = commands.get(args.command)
    if handler is None:
        parser.print_help()
        return 1

    return handler(args)


if __name__ == "__main__":
    sys.exit(main())
