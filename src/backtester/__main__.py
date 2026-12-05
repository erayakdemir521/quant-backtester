"""Allow ``python -m backtester ...`` to run the Typer CLI."""

from backtester.cli import app

if __name__ == "__main__":
    app()
