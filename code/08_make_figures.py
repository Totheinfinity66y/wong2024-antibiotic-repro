"""08 · Report figures (300 dpi PNG).

fig1_pipeline.png          data/experiment flow
fig2_data_and_splits.png   dataset sizes and per-split positive counts
fig3_pr_curves.png         precision-recall curves, GNN vs fingerprints
fig4_enrichment_overlap.png  EF@5/10 and GNN-RF top-k overlap
fig5_rationales.png        MCTS rationale highlighted on its molecule

Colours use the validated categorical order: blue, orange, aqua.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": "#c2c2c2",
    "axes.labelcolor": "#191919",
    "xtick.color": "#666666",
    "ytick.color": "#666666",
    "axes.grid": True,
    "grid.color": "#e7e7e7",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED = "#191919", "#666666"
MODEL_COLORS = {"D-MPNN": BLUE, "Morgan+RF": ORANGE, "Morgan+RDKit2D+RF": AQUA}
MODEL_LABELS = {"D-MPNN": "D-MPNN (Chemprop)", "Morgan+RF": "Morgan FP + RF",
                "Morgan+RDKit2D+RF": "Morgan + RDKit2D + RF"}


def fig_pipeline() -> None:
    """Two-row flow: E2 retraining on top, E0/E1 official artefacts below."""
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    def boxes(y, items, facecolor):
        w, h = 2.15, 1.05
        for i, text in enumerate(items):
            x = 0.35 + i * 2.4
            ax.add_patch(FancyBboxPatch((x, y), w, h,
                                        boxstyle="round,pad=0.05,rounding_size=0.10",
                                        facecolor=facecolor, edgecolor="#c2c2c2",
                                        linewidth=0.8))
            ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                    fontsize=8, color=INK, linespacing=1.35)
            if i < len(items) - 1:
                ax.add_patch(FancyArrowPatch((x + w + 0.02, y + h / 2),
                                             (x + 2.4 - 0.02, y + h / 2),
                                             arrowstyle="-|>", mutation_scale=9,
                                             color="#9c9c9c", linewidth=1))

    ax.text(0.35, 4.28, "E2 · three fits per model and strategy, shared partitions across models",
            fontsize=8.5, color=MUTED, va="center")
    boxes(3.05, ["39,124 labelled\n505 active", "3 random splits\n1 scaffold split",
                 "D-MPNN vs\nMorgan + RF", "AP, EF@k\ntop-k overlap"], "#e8f1fc")

    ax.text(0.35, 2.28, "E0 / E1 · official artefacts",
            fontsize=8.5, color=MUTED, va="center")
    boxes(1.05, ["20 official\ncheckpoints", "hit.csv\n0.409 / 0.138",
                 "3,646 → 1,261\nfiltered hits", "283 unlabelled\npredictions"], "#fdeadd")

    fig.savefig(config.FIGURES / "fig1_pipeline.png")
    plt.close(fig)


def fig_data_and_splits() -> None:
    splits = json.loads((config.SPLITS / "splits.json").read_text(encoding="utf-8"))
    tags = list(splits)
    x = np.arange(len(tags))
    width = 0.38

    fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.1))

    def grouped(ax, train_vals, test_vals, title, ylabel):
        ax.bar(x - width / 2, train_vals, width * 0.92, label="train", color=BLUE)
        ax.bar(x + width / 2, test_vals, width * 0.92, label="test", color=ORANGE)
        ax.set_xticks(x)
        ax.set_xticklabels([t.replace("_", "\n") for t in tags], fontsize=6.5)
        ax.set_title(title, color=INK)
        ax.set_ylabel(ylabel)

    rows_train = [splits[t]["train"]["rows"] for t in tags]
    rows_test = [splits[t]["test"]["rows"] for t in tags]
    grouped(axes[0], rows_train, rows_test, "Molecules per fold", "molecules")
    axes[0].set_ylim(0, max(rows_train) * 1.20)
    axes[0].legend(frameon=False, fontsize=7, loc="upper right", ncol=2,
                   handlelength=1.2, columnspacing=0.8)

    act_train = [splits[t]["train"]["actives"] for t in tags]
    act_test = [splits[t]["test"]["actives"] for t in tags]
    grouped(axes[1], act_train, act_test, "Active molecules per fold", "active molecules")
    axes[1].set_ylim(0, max(act_train) * 1.18)
    for xi, v in zip(x, act_test):
        axes[1].text(xi + width / 2, v + 6, f"{v}", ha="center", fontsize=6.5, color=INK)

    pct_train = [100 * splits[t]["train"]["active_fraction"] for t in tags]
    pct_test = [100 * splits[t]["test"]["active_fraction"] for t in tags]
    grouped(axes[2], pct_train, pct_test, "Active fraction (prevalence, %)", "active (%)")
    for xi, v in zip(x, pct_test):
        axes[2].text(xi + width / 2, v + 0.08, f"{v:.2f}", ha="center", fontsize=6.5, color=INK)
    axes[2].set_ylim(0, max(pct_test) * 1.22)

    fig.suptitle("Dataset and split composition: the scaffold split moves actives out of train",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(config.FIGURES / "fig2_data_and_splits.png")
    plt.close(fig)


def fig_pr_curves() -> None:
    curves = pd.read_csv(config.RESULTS / "pr_curves.csv")
    metrics = pd.read_csv(config.RESULTS / "metrics.csv")
    splits = sorted(curves["split"].unique())
    fig, axes = plt.subplots(1, len(splits), figsize=(4.6 * len(splits), 3.4), sharey=True)
    if len(splits) == 1:
        axes = [axes]

    grid = np.linspace(0, 1, 101)
    for ax, split in zip(axes, splits):
        sub = curves[curves["split"] == split]
        for model in [m for m in MODEL_COLORS if m in sub["model"].unique()]:
            ms = sub[sub["model"] == model]
            interp = []
            for seed, g in ms.groupby("seed"):
                g = g.sort_values("recall")
                interp.append(np.interp(grid, g["recall"], g["precision"]))
            mean = np.mean(interp, axis=0)
            sd = np.std(interp, axis=0, ddof=1) if len(interp) > 1 else np.zeros_like(mean)
            ax.fill_between(grid, np.clip(mean - sd, 0, 1), np.clip(mean + sd, 0, 1),
                            color=MODEL_COLORS[model], alpha=0.16, linewidth=0)
            ax.plot(grid, mean, color=MODEL_COLORS[model], linewidth=2,
                    label=MODEL_LABELS[model])
        prev = metrics[metrics["split"] == split]["prevalence"].mean()
        ax.axhline(prev, color=MUTED, linewidth=1, linestyle="--")
        ax.text(0.985, prev + 0.02, f"random baseline ({prev:.3f})",
                fontsize=6.5, color=MUTED, ha="right", va="bottom",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.2))
        ax.set_title("Three random splits" if split == "random" else "One scaffold split, three fits", color=INK)
        ax.set_xlabel("Recall")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("Precision")
    axes[0].legend(frameon=False, fontsize=7, loc="upper right")
    fig.suptitle("Precision–recall curves · mean of three runs ± one sample SD", fontsize=10)
    fig.tight_layout()
    fig.savefig(config.FIGURES / "fig3_pr_curves.png")
    plt.close(fig)


def fig_enrichment_and_overlap() -> None:
    metrics = pd.read_csv(config.RESULTS / "metrics.csv")
    summary = metrics.groupby(["split", "model"])[["ef5", "ef10"]].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.2))

    ax = axes[0]
    splits = sorted(summary["split"].unique())
    models = [m for m in MODEL_COLORS if m in summary["model"].unique()]
    width = 0.24
    x = np.arange(len(splits))
    for i, model in enumerate(models):
        vals = [summary[(summary["split"] == s) & (summary["model"] == model)]["ef5"].mean()
                for s in splits]
        bars = ax.bar(x + (i - 1) * width, vals, width * 0.9, label=MODEL_LABELS[model],
                      color=MODEL_COLORS[model])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.1f}",
                    ha="center", fontsize=6.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([s.capitalize() for s in splits])
    ax.axhline(1, color=MUTED, linewidth=1, linestyle="--")
    ax.set_ylabel("Enrichment factor @ 5%")
    ax.set_ylim(0, 18)
    ax.set_title("Early enrichment", color=INK)
    ax.legend(frameon=False, fontsize=7)

    ax = axes[1]
    overlap_path = config.RESULTS / "topk_overlap.csv"
    if overlap_path.exists():
        ov = pd.read_csv(overlap_path)
        for split in sorted(ov["split"].unique()):
            sub = ov[ov["split"] == split]
            ax.scatter(sub["seed"].astype(str), sub["jaccard_top50"], s=36,
                       color=BLUE if split == "random" else ORANGE, label=split, zorder=3)
        ax.set_ylabel("Jaccard(top-50 GNN, top-50 RF)")
        ax.set_title("Do the two models pick the same molecules?", color=INK)
        ax.legend(frameon=False, fontsize=7)
        ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(config.FIGURES / "fig4_enrichment_overlap.png")
    plt.close(fig)


def fig_rationales() -> None:
    path = config.RESULTS / "rationales_e3.csv"
    if not path.exists():
        path = config.RESULTS / "rationales_top20.csv"
    if not path.exists():
        candidates = sorted(config.RESULTS.glob("rationales_*.csv"))
        candidates = [c for c in candidates if not c.name.endswith("_summary.json")]
        if not candidates:
            print("no rationale file, skipping fig5")
            return
        path = candidates[0]

    from rdkit import Chem
    from rdkit.Chem import Draw
    from rdkit.Chem.Draw import rdMolDraw2D
    from rdkit.Chem.Scaffolds import MurckoScaffold
    import re

    df = pd.read_csv(path)
    df = df[df["rationale"].fillna("") != ""]

    def rat_scaffold(text: str) -> str:
        mol = Chem.MolFromSmiles(re.sub(r":\d+\]", "]", text))
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol) if mol else text

    # One panel per distinct rationale chemotype: the cephalosporins share a
    # scaffold, and showing four different ones covers the four scaffolds
    # found in E3.
    df = df.assign(_scaf=df["rationale"].map(rat_scaffold))
    df = df.drop_duplicates(subset="_scaf").head(4)
    rank_map = {}
    sel = config.RESULTS / "rationale_selection.csv"
    if sel.exists():
        s = pd.read_csv(sel)
        rank_map = dict(zip(s["SMILES"], s["rank"]))
    if df.empty:
        print("no rationales found, skipping fig5")
        return

    panels = []
    for _, row in df.iterrows():
        mol = Chem.MolFromSmiles(row["smiles"])
        rat = re.sub(r":\d+\]", "]", row["rationale"])
        sub = Chem.MolFromSmiles(rat)
        if mol is None or sub is None:
            continue
        match = mol.GetSubstructMatch(sub)
        if not match:
            continue
        panels.append((mol, list(match), row))

    n = len(panels)
    cols = 2
    rows_n = (n + 1) // 2
    fig, axes = plt.subplots(rows_n, cols, figsize=(7.0, 2.9 * rows_n))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, (mol, atoms, row) in zip(axes, panels):
        drawer = rdMolDraw2D.MolDraw2DCairo(600, 420)
        drawer.drawOptions().addAtomIndices = False
        rdMolDraw2D.PrepareAndDrawMolecule(
            drawer, mol, highlightAtoms=atoms,
            highlightAtomColors={i: (0.145, 0.49, 0.878) for i in atoms},
            highlightBonds=[mol.GetBondBetweenAtoms(a, b).GetIdx()
                            for a in atoms for b in atoms
                            if mol.GetBondBetweenAtoms(a, b) is not None],
        )
        drawer.FinishDrawing()
        png = drawer.GetDrawingText()
        ax.imshow(plt.imread(__import__("io").BytesIO(png)))
        rank = rank_map.get(row["smiles"])
        rank_txt = f"rank {int(rank)} | " if rank is not None and not pd.isna(rank) else ""
        ax.set_title(f"{rank_txt}score {row['score']:.3f} | rationale {row['rationale_score']:.3f}",
                     fontsize=8, color=INK)
    fig.suptitle("MCTS rationales: highlighted atoms are the substructure driving the prediction",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(config.FIGURES / "fig5_rationales.png")
    plt.close(fig)


def main() -> None:
    fig_pipeline()
    fig_data_and_splits()
    if (config.RESULTS / "pr_curves.csv").exists():
        fig_pr_curves()
        fig_enrichment_and_overlap()
    fig_rationales()
    print("figures written to", config.FIGURES)


if __name__ == "__main__":
    main()
