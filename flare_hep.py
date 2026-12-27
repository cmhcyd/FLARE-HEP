"""Command-line entry point for FLARE."""
from importlib.metadata import version
from pathlib import Path
import sys

__version__ = version("flare-hep")
__path__ = [str(Path(__file__).resolve().parent)]


def main():
    if sys.argv[1:] == ["--version"]:
        print(__version__)
        return
    from flare_hep.main import main as run
    return run()


if __name__ == "__main__":
    main()
