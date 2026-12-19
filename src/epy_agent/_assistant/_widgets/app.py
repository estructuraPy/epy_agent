"""Console entry point: open the agent workspace as an application.

The provider is the one the suite prefers: a choice stored by ePy Studio, or
the local provider declared in ``_config``. A hosted provider (DeepSeek, for
example) is used only when named with ``--provider`` or stored by the user,
and even then only after the user approves it in the workspace (the
session's approval gate, asked for each message). Opus is never a default:
it runs only when the user names it.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from PySide6.QtWidgets import QApplication

import epy_agent
from epy_agent._assistant._chats import list_providers
from epy_agent._assistant._widgets.controller import open_agent_workspace
from epy_agent.epy_suite_connect import preferred_model, preferred_provider

__all__ = ["APP_NAME", "build_parser", "main"]

APP_NAME = "epy_agent"
"""Program name shown in ``--help`` and ``--version``."""


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser of the application."""
    parser = argparse.ArgumentParser(
        prog=APP_NAME,
        description=(
            "Autonomous agent for the ePy suite: chat, tools and memory."
        ),
    )
    parser.add_argument(
        "--version", action="store_true", help="Show version and exit."
    )
    parser.add_argument(
        "--provider",
        choices=list_providers(),
        help=(
            "Provider for this run. Without it, the stored choice or the "
            "local default applies."
        ),
    )
    parser.add_argument(
        "--model",
        help=(
            "Model for this run. Without it, the stored model or the "
            "provider's declared default model applies."
        ),
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path.cwd(),
        help="Project folder the agent works in (default: current folder).",
    )
    parser.add_argument(
        "--lang", help="Interface language for this run."
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the agent workspace.

    Args:
        argv: Command-line arguments, or ``None`` for ``sys.argv``.

    Returns:
        The process exit code.

    """
    args = build_parser().parse_args(argv)
    if args.version:
        print(f"{APP_NAME} {epy_agent.__version__}")
        return 0
    provider = args.provider or preferred_provider()
    model = args.model or preferred_model()
    application = QApplication.instance() or QApplication(sys.argv[:1])
    workspace = open_agent_workspace(
        provider,
        model,
        project_root=args.project_root,
        language=args.lang,
    )
    workspace.show()
    return int(application.exec())


if __name__ == "__main__":  # pragma: no cover - module entry
    sys.exit(main())
