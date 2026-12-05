"""Command-line interface (placeholder; filled in during the reporting phase)."""

import typer

from backtester import __version__

app = typer.Typer(help="Event-driven backtester for US equities.", no_args_is_help=True)


@app.command()
def version() -> None:
    """Print the installed package version."""
    typer.echo(__version__)
