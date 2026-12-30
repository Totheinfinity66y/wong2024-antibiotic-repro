# Do Better Rankings Recover More Antibacterial Hits and Distinct Scaffolds?

Zhuorui Jiang, Jiaxi Guo and Yihong Zhao · Group 07 · Shanghai Jiao Tong University

**[Read the paper](paper.md)** · [LaTeX source](main.tex) · [References](references.bib) · [Study overview in Chinese](../README.md)

We compared a D-MPNN and a Morgan fingerprint random forest under the same 50-compound budget. On scaffold tests, the network's average precision exceeded the forest's by 0.0463. One split accounted for most of that difference. Across nine lists per model we counted 171 and 170 positive selections, counting repeat selections across fits. The lists shared 12.48 positives per comparison. Both models lost roughly half their coverage of distinct positive scaffolds relative to random holdout.

![Fifty ranks per list on scaffold split 21. Colored cells identify three common RF scaffolds. Black dots denote positives.](figures/occupancy.svg)

On split 21, three scaffolds accounted for 38–42 of the RF's first 50 selections but only 1–3 hits. A retrospective cap on repeated frameworks recovered more distinct scaffolds on average. Its effect on hit count changed across models and splits. The study does not establish an optimal cap.

## Trace a result to its inputs

| Paper | Evidence |
|---|---|
| Sections 1–2 and Table 1 | [Antibacterial reproduction](../report.md), [original run metrics](../results/legacy_rows.csv), [original pairs](../results/legacy_pairs.csv), [CPU solubility study](../solubility_cpu/report.md), [fixed test rows](../solubility_cpu/runs/paired_test.csv) |
| Methods and Table 2 | [Extended experiment](../supplement.md), [partitions](../results/unified/splits.csv), [training metadata](../results/unified/provenance.csv) |
| Table 3 and Figure 1 | [Main estimates](../results/unified/summary.csv), [split estimates](../results/unified/by_split.csv), [budget analysis](tables/budgets.csv) |
| Table 4 and Figure 2 | [Within-model and cross-model pairs](../results/unified/overlap.csv), [shared positives and negatives](tables/pairs.csv), [top-50 slots](tables/slots.csv), [positive ranks](tables/positive_ranks.csv), [largest group per fit](tables/concentration.csv) |
| Figure 3 and Table 5 | [Coverage and its reference](../results/unified/per_run.csv), [scaffold caps and random tie permutations](tables/caps.csv) |
| Tables 6–7 | [Common molecules](../results/unified/common_test.csv), [within-block rankings](../results/unified/common_blocks.csv), [solubility comparison](../results/solubility_comparison.csv) |

All rank analyses use frozen full-training predictions. The original benchmark, the CPU study and the 108 new fits are separate experiments. The [input snapshot](https://github.com/Totheinfinity66y/wong2024-antibiotic-repro/tree/0021f8d893d16f21eefab268bbf091fc59c65f5b) predates the manuscript. The two score archives and their computational environments are documented in the [unified guide](../unified/README.md) and the [CPU guide](../solubility_cpu/README.md).

## Run the offline checks

Run the following commands at the repository root in a Python 3.12 environment. Only the first command installs dependencies. No GPU, RDKit, PyTorch or model fitting is needed for this workflow.

```bash
python -m pip install -r manuscript/requirements.txt
python -m unified.replay
python -m unified.reconcile
python -m unittest discover -s tests -p "test_published.py" -v
python -m unittest discover -s tests -p "test_manuscript.py" -v
```

The replay recomputes 11 tables from the frozen predictions and checks the split assignments. The reconciliation step checks CPU and repeated-fit results. The manuscript tests recompute all six extra tables and check the numerical examples. To regenerate the CSVs and vector figures in this directory, run

```bash
python manuscript/analysis.py
python manuscript/figures.py
```

The frozen row identifiers start at zero. Ranks start at one. The script resolves ties by ascending canonical SMILES. In the caps table, 50 represents the unrestricted 50-slot list. A cap skips only compounds whose nonempty scaffold is already at its limit. The script never reads labels to choose replacements. The two permuted columns average the results across 200 random tie orders per fit. The same permutation is used for every cap within a draw.

## Build the public manuscript

Use pdfLaTeX with the course's Springer Nature template, including `sn-jnl.cls` and `sn-vancouver-num.bst` ([template source](https://www.springernature.com/la/authors/campaigns/latex-author-support)). Put the two template files next to [main.tex](main.tex) or in the TeX search path. The web edition uses the three SVG plots. The figure script writes the corresponding vector PDFs for LaTeX directly from the checked tables. Install the dependencies in requirements.txt, then run these commands here.

```bash
python figures.py
pdflatex -halt-on-error main.tex
bibtex main
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
```

The public edition contains the complete author contributions without student identifiers. The separate course submission uses the same manuscript, bibliography and figures. Only the private submission includes the identification column required by the course.
