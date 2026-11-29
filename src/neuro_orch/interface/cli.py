"""Command-line interface. Commands are added in later tasks (run, replay, benchmark)."""

import typer

from neuro_orch import __version__

app = typer.Typer(name="neuro-orch", no_args_is_help=True, add_completion=False)


@app.callback()
def _root() -> None:
    """CP-SAT rolling-horizon scheduler for multi-agent LLM workflows."""
    # A callback keeps Typer in group mode even while only one command exists.


@app.command()
def version() -> None:
    """Print the installed version."""
    typer.echo(__version__)
