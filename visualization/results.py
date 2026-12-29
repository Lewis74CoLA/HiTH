"""Plot task comparisons, measurement assistance and tonsil marker associations."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

from hith.comparison import METRICS

COLORS = ["#196861", "#E17C42", "#5C79A6", "#A77BA7", "#778633",
          "#BC5169", "#796148", "#329BBB"]


def matrix_page(pdf, data, title, note):
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    array = data.to_numpy(float)
    # Normalize within columns for color only. Text reports the original scale.
    low = np.nanmin(array, axis=0)
    scale = np.ptp(array, axis=0)
    values = (array - low) / np.where(scale > 0, scale, 1)
    ax.imshow(values, cmap="GnBu", vmin=-.12, vmax=1.15, aspect="auto")
    for (i, j), v in np.ndenumerate(array):
        ax.text(j, i, f"{v:.4f}", va="center", ha="center", color="white" if values[i, j] > .72 else "#162739")
    ax.set_xticks(range(len(data.columns)), data.columns, rotation=15, ha="right")
    ax.set_yticks(range(len(data)), data.index)
    ax.set_title(title, loc="left", pad=20, weight="bold")
    ax.set_xlabel(note + "\nDarker cells indicate larger values within each column.", labelpad=16)
    for spine in ax.spines.values():
        spine.set_visible(False)
    pdf.savefig(fig)
    plt.close(fig)


def curves(pdf, data, x, legend, title, xlabel):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for ax, metric in zip(axes.flat, METRICS):
        for i, (name, subset) in enumerate(data.groupby(legend)):
            subset = subset.sort_values(x)
            ax.plot(subset[x], subset[metric], "o-", color=COLORS[i], label=name)
        ax.set_xticks(sorted(data[x].unique()))
        ax.set(xlabel=xlabel, ylabel=metric)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.22)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(title, weight="bold")
    pdf.savefig(fig)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("examples", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    d = pd.read_table(a.summary).replace({"model": {"F111": "HiTH", "Z_F111": "z-score"}})
    with PdfPages(a.output) as pdf:
        rna = d[d.panel == "2b"].copy()
        rna["scope"] = rna.scope.str.replace("FULL_SECTION_", "", regex=False)
        for panel, scopes in [("2d", sorted(s for s in rna.scope.unique() if " " in s)),
                              ("2e", ["Unified", "A1", "A2", "B1", "B2"])]:
            for metric in METRICS:
                table = rna.pivot(index="model", columns="scope", values=metric)[scopes]
                matrix_page(pdf, table, f"Fig. {panel}   |   {metric} by evaluation design", "Equal task weights")
        for panel, title in [("scale", "Fig. 3b   |   Fields of view"), ("shuffle", "Fig. 3c   |   Image permutation"),
                             ("H1", "Fig. 3d   |   Target transformation"), ("encoder", "Image encoders"),
                             ("pred", "Base predictors")]:
            matrix_page(pdf, d[d.panel == panel].set_index("model")[METRICS], title,
                        "Higher correlations and lower errors indicate better predictions.")
        aa, ab, ac, ad = [pd.read_table(a.examples / f"assistance_{k}.tsv") for k in "abcd"]
        curves(pdf, aa.pivot(index=["K", "condition"], columns="metric", values="raw_value").reset_index(),
               "K", "condition", "Fig. 4a   |   Random anchors", "Anchor channels")
        curves(pdf, ab, "K", "strategy", "Fig. 4b   |   Anchor selection", "Anchor channels")
        matrix_page(pdf, ac.set_index("K"), "Fig. 4c   |   Paired gains over permuted residuals",
                    "Rows give anchor count. Positive values favor the original residuals.")
        ad["percent"] = ad.fraction * 100
        curves(pdf, ad.pivot(index=["percent", "method"], columns="metric", values="mean").reset_index(),
               "percent", "method", "Fig. 4d   |   Seven-section evaluation", "Reference locations (%)")
        assoc = pd.read_table(a.examples / "associations.tsv")
        for panel, group in assoc.groupby("panel"):
            table = group.pivot(index=["target", "marker"], columns="section", values="estimate")
            table.index = [" / ".join(i) for i in table.index]
            label = "Adjusted rank correlation" if panel == "5f" else "Marker increase (%)"
            matrix_page(pdf, table, f"Fig. {panel}   |   {label}", "Tonsil sections A and B")
    print(a.output)


if __name__ == "__main__":
    main()
