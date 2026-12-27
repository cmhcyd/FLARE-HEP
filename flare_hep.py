"""Command-line entry point for FLARE."""
from importlib.metadata import version

__version__ = version("flare-hep")


def main():
    from main import main as run
    return run()
