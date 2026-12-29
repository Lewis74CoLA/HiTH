"""Draw a diagnostic Fig. S2 summary of matched tissue endpoints."""
import argparse

import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table")
    parser.add_argument("output")
    args = parser.parse_args()
    frame = pd.read_table(args.table)
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    names = dict(a="Immune markers", b="Marker sets", c="Composition", d="PD-1",
                 e="Co-enrichment", f="Distance profiles", g="Regional enrichment")
    labels = [names[k[0]] + "   " + k[1:].strip() for k in frame.group]
    ax.barh(labels, frame.improved / frame.records, color="#237c79")
    for i, r in enumerate(frame.itertuples()):
        ax.text(r.improved / r.records + .015, i, f"{r.improved}/{r.records}", va="center")
    ax.set(xlim=(0, 1.16), xticks=[0, .25, .5, .75, 1], xlabel="Fraction improving on both unimodal models")
    ax.invert_yaxis()
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_title("Fig. S2   Tissue composition and architecture", loc="left", pad=16)
    fig.savefig(args.output)
    plt.close(fig)


if __name__ == "__main__":
    main()
