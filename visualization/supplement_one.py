"""Plot Fig. S1 transfer contrasts from matched summary files."""
import argparse
from pathlib import Path

from .comparisons import PdfPages, transfer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output")
    args = parser.parse_args()
    with PdfPages(args.output) as pdf:
        transfer(pdf, args.directory)


if __name__ == "__main__":
    main()
