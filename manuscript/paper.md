# Do Better Rankings Recover More Antibacterial Hits and Distinct Scaffolds?

**Zhuorui Jiang, Jiaxi Guo and Yihong Zhao**  
Shanghai Jiao Tong University, Shanghai, China · Group 07

[Source and data guide](README.md) · [LaTeX](main.tex) · [BibTeX](references.bib)

## Abstract

Ranking a library and choosing 50 molecules from it are distinct tasks. We asked whether higher average precision (AP) translates into more antibacterial hits and broader scaffold coverage at that budget. We compared a directed message passing neural network (D-MPNN) with a Morgan fingerprint random forest on 39,124 compounds with *Staphylococcus aureus* activity labels. For each of three random and three scaffold holdouts, we trained each model three times. On unseen scaffolds, the D-MPNN achieved higher mean AP (0.3345 versus 0.2882), reversing the order in our earlier fixed split. One holdout accounted for most of the difference. The two models recovered 19.00 and 18.89 positives per 50 selections, yet shared only 19.78 selections, including 12.48 positives. Relative to random holdout, hit counts fell by 19% and 15%, while the number of distinct scaffolds among hits fell by 49% and 54%. Both models also covered fewer scaffolds than expected from an equally large sample of positives in the same test set. Limiting repeated scaffolds improved mean coverage in an exploratory analysis, but the change in hit yield varied by model and split. Reporting both outcomes reveals a loss of structural breadth that hit counts alone understate.

**Keywords**  Antibacterial activity, Virtual screening, Scaffold holdout, Molecular graphs, Average precision

## 1 Introduction

In our first antibacterial comparison, two models achieved nearly identical average precision (AP), 0.4230 and 0.4204. Only 21 of their top 50 compounds overlapped, including 15 actives. If a screen seeks distinct chemical series, how much does ranking the full test set tell us about the first 50 choices?

Screening is one of several stages at which learned molecular representations can inform drug discovery [1]. Wong et al. used growth-inhibition data for *Staphylococcus aureus* to score a library of over 12 million compounds. They combined predictions of activity and cytotoxicity with structural filters, substructure explanations and experimental follow-up [2]. Their study illustrates why a list of high scores has to be evaluated in terms of the compounds it contains. Ten active analogues of one compound and ten actives from different structural families offer different starting points for follow-up.

Two lines of work inform our comparison. Message passing neural networks learn molecular representations by exchanging local information before pooling it into a molecular prediction [3]. Yang et al. used directed bonds to prevent messages from immediately returning along the same bond and found that comparisons with fixed descriptors depended on data and evaluation design [4]. Morgan fingerprints instead encode circular atom environments in a fixed representation [5]. A random forest (RF) can learn a nonlinear predictor from these features [6]. In parallel, virtual screening studies have measured recovery of active scaffolds near the top of a ranking [7]. Counting distinct molecular frameworks [8] makes it possible to ask which structures a limited budget represents.

We bring these comparisons together in one retrospective study. We first ask whether the ordering of the two models by AP survives a change of held-out scaffolds. We then ask how many positives the models recover at a fixed budget and whether they select the same molecules. Finally, we ask whether a drop in scaffold coverage can be explained by fewer hits and a smaller pool of active scaffolds. Our contribution is a paired evaluation that separates changes in training from changes in test membership, compares coverage at the observed hit count, and traces list concentration back to individual predictions. An independent solubility reproduction provides a check on the graph implementation and the grouping procedure.

## 2 Reproduction and motivation

### 2.1 What the published study establishes

Wong et al. reported an area under the precision–recall curve (AUPRC) of 0.364 for ten Chemprop models augmented with RDKit descriptors [2, 9]. For candidate novelty, they compared each hit with active training compounds by fingerprint Tanimoto similarity and applied structural exclusions, including β-lactam and quinolone cores. Our scaffold holdout acts earlier. It withholds complete groups *before fitting*, so we can measure generalization to unseen frameworks. An unseen framework may still resemble a training molecule under a fingerprint metric.

Using the released data and checkpoints [10], we recovered the example compound score of 0.409162 with the 20-model screening ensemble and a substructure score of 0.138 using tree search [11]. Filtering the 3,646 supplied hits retained 1,261. Our implementation used a strict similarity cutoff of < 0.5, whereas the article describes ≤ 0.5. Agreement in the final count alone cannot establish identical membership. The 186 entries in the released rationale file came from a separate step. We also recovered qualifying fragments for seven of eight selected examples with one checkpoint. These checks address computational reproducibility. We did not rescore the entire screening library or perform new assays. We excluded the separate 283-compound prediction file from evaluation because it lacked activity labels.

### 2.2 Why the first antibacterial comparison needed a new control

The released training file contained 39,312 records, of which 512 were positive. All structures parsed with RDKit [12]. We removed 188 redundant records by canonical isomeric SMILES, retaining the positive label in each of two conflicting groups. The analysis set contained 39,124 distinct structures and 505 positives (1.29%). We call a selected molecule a *hit* when it carries this positive label.

In our first comparison, Chemprop v1 used a D-MPNN with normalized two-dimensional descriptors, mean aggregation and a 30-epoch budget. We compared it with a 500-tree Morgan RF and a second RF augmented with descriptors. The three stratified random splits used seeds 42, 43 and 44. The scaffold routine assigned groups in descending order of size, broke ties by key and used individual SMILES for 578 acyclic molecules. We verified identical row hashes across all three nominal scaffold runs. The network initialization seed stayed at zero while the batch order varied. Thus, only the random runs measured variation across test sets.

**Table 1.** Our original antibacterial comparison. AP is the mean of three runs. The random row averages three distinct partitions. The scaffold row repeats one partition. RF+ adds RDKit descriptors to the fingerprints.

| Holdout | Train positives | Test positives | D-MPNN AP | RF AP | RF+ AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stratified random | 404 | 51 | 0.3351 | 0.3666 | 0.3828 |
| Fixed scaffold | 196 | 155 | 0.1571 | 0.1872 | 0.1894 |

Both forest variants led the network on average in Table 1. However, the scaffold training set contained less than half as many positives, and test prevalence rose from 1.30% to 3.96%. The example in Section 1 came from random split 42, where the network recovered 21 hits and the forest 23. These observations motivated both the new control over data composition and our comparison of the actual lists.

### 2.3 What the independent solubility study contributed

We also tested a D-MPNN on 500 log-solubility measurements from the Chemprop v2.3.1 example file [13]. This is a teaching sample with 498 distinct canonical structures. We kept repeated measurements together, including a pair with labels 0.06 and 1.09. We make no assumption that the sample represents the entire ESOL benchmark used by Yang et al. [4].

The CPU study used Chemprop 2.3.1 and first held out 50 rows with seed 42, using 399 training and 51 validation rows. On bond $1\to0$ of solubility row 1, the message sum contained $2\to1$ and $5\to1$ and excluded $0\to1$. Reversing the atom numbering for all 50 test structures changed any prediction by at most $9.54\times10^{-7}$. The model could still make large errors. On row 482 it predicted $-5.143$ after five epochs for a measured value of $-8.003$. A separate fit with a 50-epoch budget predicted $-8.109$.

Across these 50 rows, root mean squared error (RMSE) was 1.7461 for the training mean, 1.4735 for the five-epoch network and 1.3593 for the RF. The longer run, selected at epoch 33 by validation RMSE, reached 0.7032 and had smaller absolute error than the RF on 36 rows. The learning-rate schedule also changed. This dependence on training budget prompted us to fix the training procedure within each endpoint. The CPU study then randomized whole scaffold groups across three splits, fitting each model once per split. We used that grouping rule in the extension and added repeated fits on every split.

## 3 Extension study

### 3.1 Crossing data splits with training seeds

We used the same grouping algorithm for both endpoints. For random holdout the key was the canonical isomeric SMILES. For scaffold holdout the key was the Bemis–Murcko framework without chirality, computed with RDKit 2023.09.6. All acyclic molecules shared the empty key. We set validation and test capacities to $\lceil n/10\rceil$ each. Groups larger than half that capacity stayed in training. We shuffled the sorted eligible keys using seeds 7, 21 and 84, filled the test set and then the validation set, skipping groups that would not fit intact, and assigned the remainder to training. Labels played no role in this allocation.

The antibacterial partitions contained 31,298 training, 3,913 validation and 3,913 test molecules (Table 2). The three scaffold tests covered 11,096 distinct molecules, sharing 122–326 molecules per pair. None contained the acyclic group. For solubility, each partition had 400, 50 and 50 rows. The 134 acyclic and 121 benzene-framework measurements exceeded the group limit of 25 and always stayed in training under scaffold holdout. We verified that no canonical structure crossed subsets and that scaffold holdouts had no shared scaffold keys. All 18 solubility row sets matched the CPU study by hash.

**Table 2.** Composition of the six antibacterial partitions. Seen counts test molecules whose scaffold occurs in training. Available counts distinct nonempty scaffolds among *all* test positives.

| Holdout | Seed | Train positives | Validation positives | Test positives | Seen | Available |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 7 | 397 | 53 | 55 | 3,504 | 50 |
| Random | 21 | 403 | 48 | 54 | 3,515 | 49 |
| Random | 84 | 397 | 51 | 57 | 3,488 | 55 |
| Scaffold | 7 | 398 | 43 | 64 | 0 | 40 |
| Scaffold | 21 | 413 | 42 | 50 | 0 | 30 |
| Scaffold | 84 | 371 | 79 | 55 | 0 | 36 |

We crossed each split with three fit seeds (101, 202 and 303) for each model. This yielded 36 fits per task with the full training sets. Another 36 antibacterial fits used the count-matched training sets described below, giving 108 new fits. The 36 antibacterial network fits ran on two Tesla T4 GPUs. The remaining fits ran on CPUs. Each task had its own weights and loss.

### 3.2 Predictors and model selection

Both RF models used 500 trees and 2,048-bit Morgan fingerprints of radius two. The classifier used balanced class weights. The D-MPNN used Chemprop 2.2.1 graph features and a shared PyTorch implementation [9, 14]. For directed bond $u\to v$, we exclude the reverse bond when summing incoming messages, giving

$$
m_{u\to v}=\sum_{w\in\mathcal{N}(u)\setminus\{v\}}h_{w\to u}.
\tag{1}
$$

Here $\mathcal{N}(u)$ denotes the neighbors of atom $u$. The depth-three network had 300 hidden units and 318,301 trainable parameters. It summed the final atom vectors, divided by 100 and applied a feedforward head. No auxiliary molecular descriptors were appended. We checked outputs and gradients against Chemprop modules with identical weights.

Each network ran for 50 epochs with Adam. The learning rate rose from $10^{-4}$ to $10^{-3}$ over two epochs and then decayed exponentially to $10^{-4}$. For classification we used unweighted binary cross-entropy, batches of 256 and the checkpoint with the highest validation AP. For regression we standardized targets on the training data, used squared error and batches of 32, and selected the lowest validation RMSE on the original scale. Fit seeds affected both network initialization and batch order.

### 3.3 Ranking, list membership and coverage

We computed non-interpolated AP using scikit-learn [15]. With $P_i$ and $R_i$ denoting precision and recall at successive distinct score thresholds in descending order and $R_0=0$,

$$
\mathrm{AP}=\sum_i (R_i-R_{i-1})P_i .
\tag{2}
$$

Chemprop v1 selected checkpoints using trapezoidal integration. On the same network scores for random split 42, that integral was 0.4176 and AP was 0.4230. We keep the published AUPRC under its original name and compare our own test predictions using AP throughout.

We retained the 50 slots of our first comparison, about 1.28% of each test set. We sorted scores in descending order, resolving ties by ascending canonical SMILES. For the first $k$ positions, $H_k$ counts positive labels and $C_k$ counts distinct nonempty scaffolds among those positives. Acyclic hits contribute to $H_k$ alone. For a pair of lists $A,B$ from the same test set, we measured the intersection size and Jaccard similarity $|A\cap B|/|A\cup B|$. We compared the three pairs of fits within each model with all nine pairs across models, separating shared positives from shared negatives.

Coverage depends on which scaffolds are available and how many hits are recovered. We therefore used a finite-population rarefaction calculation [16]. Given $N$ test positives, of which $n_g$ have nonempty scaffold $g$, the expected number of scaffolds in $h$ uniformly sampled positives without replacement is

$$
E(C\mid h)=\sum_{g\ne\varnothing}
\left[1-\frac{\binom{N-n_g}{h}}{\binom{N}{h}}\right].
\tag{3}
$$

Each term is the probability that at least one member of $g$ appears. Acyclic positives remain in the pool. We evaluated Eq. (3) for each fit at its actual $h=H_{50}$ before averaging. This descriptive reference requires test labels and cannot select candidates.

### 3.4 Controls and aggregation

To standardize test prevalence, we reweighted positives by $\pi/p$ and negatives by $(1-\pi)/(1-p)$, where $p$ is test prevalence and $\pi=505/39124$. For the training control we sampled 196 positives and 30,885 negatives per split, matching the earlier positive count and the smallest available negative count. All fits shared that split's subset and unchanged validation and test sets.

We also intersected the union of random tests with the union of scaffold tests. For each shared molecule and fit seed we used the first held-out score per protocol in seed order 7, 21, 84 and checked all six orders. To assess ensembling, we averaged the three scores per molecule within each model and split before computing metrics.

We averaged metrics within splits and then weighted the three splits equally. We report the sample standard deviation (SD) of split means and the root mean square of within-split training SDs. List pairs follow the same averaging order. Overlapping tests and reuse of fits preclude treating scores or pairs as independent replicates.

### 3.5 Exploratory tests of the selection rule

We revisited the rankings at budgets of 10, 25 and 100. At 50 slots we also capped each nonempty scaffold at one, two or three molecules. We scanned each scaffold-test ranking in order, skipping groups already at the cap until 50 slots were filled. This rule uses no labels and leaves model scores fixed. We repeated it with 200 random tie orders per fit, sharing each order across caps. The primary results prompted these analyses, which use the same test data.

## 4 Results

### 4.1 One holdout drives the change in model order

With full training sets the D-MPNN ranked ahead of the RF on average under both holdout procedures (Table 3). The mean AP advantage was 0.0106 on random tests and 0.0463 on scaffold tests. In each of the four comparisons, the variation in mean AP across test partitions exceeded the variation from repeated training within partitions.

**Table 3.** Full-training results. AP is the mean and SD across three split means. Fit SD summarizes variation within splits. $H_{50}$ and $C_{50}$ are mean counts of hits and their distinct nonempty scaffolds.

| Holdout | Model | AP ± SD | Fit SD | Hits | Scaffolds |
| --- | --- | ---: | ---: | ---: | ---: |
| Random | D-MPNN | $0.4160\pm0.0500$ | 0.0240 | 23.44 | 21.67 |
| Random | RF | $0.4054\pm0.0747$ | 0.0043 | 22.33 | 21.33 |
| Scaffold | D-MPNN | $0.3345\pm0.0247$ | 0.0102 | 19.00 | 11.00 |
| Scaffold | RF | $0.2882\pm0.0614$ | 0.0149 | 18.89 | 9.78 |

The average obscures a change of sign (Fig. 1). The RF led on scaffold split 7 by 0.0269 AP. The D-MPNN led on split 21 by 0.1348 and on split 84 by 0.0310. On split 21, network AP was 0.3627 and RF AP was 0.2279. As a post hoc sensitivity check, averaging only splits 7 and 84 leaves an advantage of 0.0020. We retain split 21 in all primary estimates. The reversal relative to Table 1 shows that the model order was sensitive to the evaluation protocol. Several aspects of that protocol changed together.

![Model differences on each scaffold test](figures/contrasts.svg)

**Figure 1.** Model differences on each scaffold test. Positive values favor the D-MPNN. Circles show means over three fits and diamonds give equal weight to each split. On split 84 the model with higher AP recovered fewer hits and fewer scaffolds.

### 4.2 Similar hit counts conceal different selections

At 50 slots the models differed by just 0.11 hits on average. The nine D-MPNN lists contained 171 positive selections in total and the nine RF lists contained 170, counting repeated selections across fits. Six of the nine forest runs had ties spanning rank 50. Choosing the least or most favorable members of those ties gives attainable mean hit counts of 18.56 and 19.22. The network mean of 19.00 lies inside this range. These bounds measure sensitivity to ties.

The budget itself affected the comparison. Across scaffold tests, mean D-MPNN and RF yields were 6.78 and 4.78 hits at ten slots, 13.44 and 10.11 at 25, and 25.00 and 25.67 at 100. Split 84 illustrates how the ordering changes. At 25 slots the D-MPNN led by one hit. In positions 26 through 50 it added 4.67 positives while the RF added 8.67, leaving the RF ahead by three at the original budget.

**Table 4.** Membership of top-50 lists on the same scaffold test. Counts and Jaccard similarities were computed separately for each pair and then averaged. Shared hits are the positives in the intersection.

| Comparison | Pairs per split | Shared | Shared hits | Jaccard |
| --- | ---: | ---: | ---: | ---: |
| D-MPNN retraining | 3 | 36.78 | 17.33 | 0.587 |
| RF retraining | 3 | 45.22 | 17.67 | 0.837 |
| D-MPNN versus RF | 9 | 19.78 | 12.48 | 0.261 |

Changing model family altered the lists more than retraining either model on each of the three test sets (Table 4). The mean intersection contained 12.48 positives and 7.30 negatives. The network contributed a further 6.52 positives absent from the forest list, and the forest contributed 6.41 absent from the network list. Combining the complete lists would require 80.22 slots on average. The model-specific hits therefore do not establish a gain at a budget of 50.

The smallest intersection occurred on split 21, where only 8.44 compounds appeared on both lists, compared with 21.33 and 29.56 on splits 7 and 84. On split 21, rows 119, 238 and 416 shared one scaffold. All three appeared between ranks 5 and 21 in every network fit and between ranks 115 and 133 in every forest fit. Together they contributed three extra hits to the network but only one scaffold.

![All 50 ranks on scaffold split 21](figures/occupancy.svg)

**Figure 2.** All 50 ranks on scaffold split 21. Each row is a fit. Colored cells mark the three scaffolds most common across RF lists, with minimum test row IDs 8 (A), 2808 (B) and 1668 (C). Gray pools all other scaffolds. Dots mark positive labels. No member of A, B or C reached the network's first 50.

The converse problem was a concentration of false positives (Fig. 2). Scaffold A had 55 test molecules, seven positive. It occupied 19, 19 and 23 of the forest's first 50 positions, yielding one, two and three hits. Scaffolds B and C took a further 19 positions in every RF list without a hit. In total, just three scaffolds consumed 38–42 slots. This localized failure helps explain the large gap on split 21.

### 4.3 Scaffold coverage falls further than hit yield

Switching from random to scaffold holdout reduced mean hit counts by 19.0% for the D-MPNN and 15.4% for the RF. The corresponding drops in distinct scaffolds among hits were 49.2% and 54.2% (Table 3). We calculated these percentages from unrounded means. No acyclic positives appeared among the first 50 in these full-training runs.

Some of the difference was already visible in the test pools. The mean number of available positive scaffolds fell from 51.33 to 35.33, despite a slight increase in the mean number of test positives from 55.33 to 56.33. Holding out whole groups can put several active analogues in the same test set. For instance, rows 78, 261, 330 and 343 on split 84 all had the same scaffold. Both models recovered all four in every fit. Four correct selections therefore added only one framework.

![Scaffold coverage at the observed hit count](figures/coverage.svg)

**Figure 3.** Scaffold coverage at the observed hit count. For each fit, the reference draws as many positives as the model recovered from the same test pool using Eq. (3). Points average the three fits. A longer line to the right indicates greater concentration of hits relative to that pool.

Even after conditioning on hit count and the test pool, observed coverage fell below the reference on every scaffold split (Fig. 3). The D-MPNN covered 11.00 scaffolds against an expectation of 15.44, and the RF covered 9.78 against 15.37. The mean shortfalls were 4.44 and 5.60 scaffolds, calculated before rounding. Under random holdout they were just 0.86 and 0.09. The loss thus included both a narrower range of available frameworks and concentration within that range.

### 4.4 Limiting repeated scaffolds changes the trade-off

We next limited the number of slots per scaffold without changing model scores (Table 5). With a limit of two, RF coverage rose from 9.78 to 15.00 scaffolds. Mean hits rose from 18.89 to 20.67, but the change varied sharply by split. Mean RF yield was unchanged on split 7, rose by 9.33 hits on split 21 and fell by 4.00 on split 84. On split 21 it discarded 3.00 positives from the unrestricted list and found 12.33 in the replacements. It had to reach rank 157 on average to fill the 50 slots.

**Table 5.** Exploratory caps on molecules per scaffold. Each list still contains 50 molecules. The last three columns show the change in hits from the unrestricted ranking in each split. No cap was chosen on a validation set.

| Model | Cap | Hits | Scaffolds | Δ hits, split 7 | Δ hits, split 21 | Δ hits, split 84 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| D-MPNN | None | 19.00 | 11.00 | — | — | — |
| D-MPNN | 3 | 17.11 | 11.78 | $-3.00$ | $0.00$ | $-2.67$ |
| D-MPNN | 2 | 15.44 | 12.22 | $-2.67$ | $-3.00$ | $-5.00$ |
| D-MPNN | 1 | 11.89 | 11.89 | $-6.67$ | $-7.00$ | $-7.67$ |
| RF | None | 18.89 | 9.78 | — | — | — |
| RF | 3 | 20.89 | 13.44 | $-0.33$ | $+9.33$ | $-3.00$ |
| RF | 2 | 20.67 | 15.00 | $0.00$ | $+9.33$ | $-4.00$ |
| RF | 1 | 15.22 | 15.22 | $-5.67$ | $+4.00$ | $-9.33$ |

For the D-MPNN the same two-per-scaffold limit increased coverage by 1.22 scaffolds and cost 3.56 hits. When we randomized tied scores, the RF's unrestricted and capped yields averaged 19.03 and 20.83 hits, respectively. Its corresponding coverage was 9.78 and 15.03. The contrast between models persisted, although its magnitude depended on the held-out chemistry.

### 4.5 Controls for prevalence, training data and ensembling

Standardizing test prevalence barely changed the random-minus-scaffold AP gaps (Table 6). Matching training counts reduced the gaps because performance fell more on random tests. This intervention also changed the identities of training molecules. A single subset per split cannot isolate the causal contribution of positive sample size.

**Table 6.** Difference in AP between random and scaffold tests, computed before rounding. Standardized AP reweights test labels to the pooled prevalence. Common rows use unweighted AP on molecules tested under both procedures.

| Training | Test comparison | D-MPNN | RF |
| --- | --- | ---: | ---: |
| Full | Observed prevalence | 0.0815 | 0.1172 |
| Full | Standardized prevalence | 0.0848 | 0.1174 |
| Matched | Standardized prevalence | 0.0462 | 0.0651 |
| Full | Common rows | 0.1560 | 0.1142 |
| Matched | Common rows | 0.0902 | 0.0274 |

Among the 3,023 molecules tested under both procedures, 53 were positive. With full training, network AP was 0.5257 under random holdout and 0.3697 under scaffold holdout. RF AP was 0.4115 and 0.2973. The direction persisted across all six seed orders. Because pooling predictions combines scores from different fits, we also compared ranks within the nine disjoint blocks defined by the two source splits. For each model, scaffold AP was lower in eight of nine blocks. With matched training, this fell to seven for the network and four for the RF. Each block contained only 4–11 positives.

Averaging three network predictions on scaffold tests raised AP from 0.3345 to 0.3584, with little change in hits (19.00 to 19.33) and none in mean coverage (11.00). RF AP fell from 0.2882 to 0.2831. The network ensemble offers a second example of a ranking gain with little effect at a fixed cutoff.

### 4.6 Solubility errors on matched partitions

The independent CPU reproduction and the repeated fits yielded similar solubility results on identical partitions (Table 7). The new D-MPNN mean RMSE rose by 0.1518, or 21.9%, under scaffold holdout. This increase was close to the CPU study's 21.3%. For the 35 rows tested under both procedures the network's RMSE rose from 0.8629 to 1.0580. The RF's rose from 1.6616 to 1.9020. The regression task supports the sensitivity of evaluation to grouping, while the ranking and coverage conclusions concern the antibacterial task alone.

**Table 7.** Solubility RMSE in the supplied log units. The CPU reproduction used one fit per split. The extension averaged three fits per split and reports the SD of three split means. The initial seed-42 experiment is excluded.

| Model | Holdout | CPU reproduction | Extension |
| --- | --- | ---: | ---: |
| D-MPNN | Random | 0.6915 | $0.6926\pm0.0675$ |
| D-MPNN | Scaffold | 0.8389 | $0.8444\pm0.1032$ |
| RF | Random | 1.5096 | $1.5203\pm0.1625$ |
| RF | Scaffold | 1.6415 | $1.6433\pm0.2617$ |

## 5 Discussion

A model can improve AP by moving a positive from rank 18 to rank 3 without changing a single member of the top 50. In contrast, moving a positive from rank 51 to rank 50 changes the yield. Whether that change adds a new scaffold depends on which molecules have already been selected. These three outcomes answer different questions about the same scores. Split 84 and the network ensemble show how easily they can diverge.

The two forms of concentration we observed also have different consequences. On split 84 a group of four positives increased hit yield but added only one scaffold. On split 21 the RF repeatedly assigned high scores to members of three groups containing many negatives. A cap can remove valuable analogues in the first situation and free slots for missed positives in the second. The forest's apparent benefit from a two-member cap depended on one split. For a future study, the appropriate test would be to specify the relative value of an additional hit and an additional scaffold, choose a rule using validation data, and evaluate it once on an untouched collection.

Several limits affect interpretation. First, three partially overlapping test sets from a single antibacterial screen cannot establish a stable winner. The earlier and current protocols also differ in descriptor inputs, grouping, training schedules and software. Their difference in model order cannot identify the contribution of any one change. Second, rarefaction accounts for the available positive pool and hit count but treats all positive subsets of that size as equally likely. A structurally coherent series may genuinely be easier to recognize. A shortfall from this reference does not establish a defect in the scoring model.

Third, a scaffold is a structural definition. Closely related frameworks can receive different keys, and members of one scaffold can differ in activity. The present labels support a retrospective evaluation of selection. Establishing a new antibiotic class would require additional chemical and experimental evidence. Finally, the large groups held in training excluded 51% of solubility rows from scaffold testing. That study quantifies performance on the remaining groups. Its errors cannot be pooled with antibacterial AP or interpreted as transfer between tasks.

## 6 Conclusion

Across three scaffold holdouts, a mean AP advantage of 0.0463 for the D-MPNN coincided with just one additional hit over nine 50-compound lists. Roughly 30 of the 50 molecules in each list were absent from the other model's list. The larger and more consistent finding was the loss of structural breadth. Both models recovered about half as many distinct active scaffolds under scaffold holdout as under random holdout, and both concentrated hits within the available pool. For a screen seeking diverse starting points, we recommend reporting the identities shared by competing lists, their hit counts and their distinct positive scaffolds at the intended budget, alongside AP for each split.

## Data and code availability

The [project repository](https://github.com/Totheinfinity66y/wong2024-antibiotic-repro) contains the original reports, split assignments, training records, test predictions and analysis scripts. We reproduced 11 tables from 108 fits and matched all 18 solubility row sets. An independent NumPy calculation recovered 400 test scores from eight archived CPU networks to within $1.2\times10^{-6}$. The archived inputs are available at commit [0021f8d](https://github.com/Totheinfinity66y/wong2024-antibiotic-repro/tree/0021f8d893d16f21eefab268bbf091fc59c65f5b). The [manuscript directory](https://github.com/Totheinfinity66y/wong2024-antibiotic-repro/tree/main/manuscript) includes the budget, rank and scaffold-cap analyses. All three figures use our group's predictions and the released activity labels [10]. Row numbers refer to zero-based identifiers in the respective analysis files.

## Group Information and Contributions

Group 07, Machine Learning, Shanghai Jiao Tong University.

| Member | Main contributions |
|---|---|
| Zhuorui Jiang | Reproduced the solubility experiments on CPU and compared the two predictors. |
| Jiaxi Guo | Reproduced the antibacterial study and conducted the extension experiments. |
| Yihong Zhao | Conducted the extension experiments and wrote the manuscript. |

We used AI assistance for scripting, checking numerical results, preparing figures, drafting the English text and typesetting the manuscript.

## References

1. Vamathevan J, Clark D, Czodrowski P, Dunham I, Ferran E, Lee G, et al. Applications of machine learning in drug discovery and development. Nat Rev Drug Discov. 2019;18(6):463–477. <https://doi.org/10.1038/s41573-019-0024-5>.

2. Wong F, Zheng EJ, Valeri JA, Donghia NM, Anahtar MN, Omori S, et al. Discovery of a structural class of antibiotics with explainable deep learning. Nature. 2024;626(7997):177–185. <https://doi.org/10.1038/s41586-023-06887-8>.

3. Gilmer J, Schoenholz SS, Riley PF, Vinyals O, Dahl GE. Neural message passing for quantum chemistry. In: Proceedings of the 34th International Conference on Machine Learning. vol. 70 of Proceedings of Machine Learning Research. PMLR; 2017. p. 1263–1272. Available from: <https://proceedings.mlr.press/v70/gilmer17a.html>.

4. Yang K, Swanson K, Jin W, Coley C, Eiden P, Gao H, et al. Analyzing learned molecular representations for property prediction. J Chem Inf Model. 2019;59(8):3370–3388. <https://doi.org/10.1021/acs.jcim.9b00237>.

5. Rogers D, Hahn M. Extended-connectivity fingerprints. J Chem Inf Model. 2010;50(5):742–754. <https://doi.org/10.1021/ci100050t>.

6. Breiman L. Random forests. Machine Learning. 2001;45(1):5–32. <https://doi.org/10.1023/A:1010933404324>.

7. Fan N, Hirte S, Kirchmair J. Maximizing the performance of similarity-based virtual screening methods by generating synergy from the integration of 2D and 3D approaches. Int J Mol Sci. 2022;23(14):7747. <https://doi.org/10.3390/ijms23147747>.

8. Bemis GW, Murcko MA. The properties of known drugs. 1. Molecular frameworks. J Med Chem. 1996;39(15):2887–2893. <https://doi.org/10.1021/jm9602928>.

9. Heid E, Greenman KP, Chung Y, Li SC, Graff DE, Vermeire FH, et al. Chemprop: A machine learning package for chemical property prediction. J Chem Inf Model. 2024;64(1):9–17. <https://doi.org/10.1021/acs.jcim.3c01250>.

10. Wong F. Supporting code for Discovery of a structural class of antibiotics with explainable deep learning [dataset]. Zenodo, v1; 2023. Available from: <https://doi.org/10.5281/zenodo.10095879>.

11. Jin W, Barzilay R, Jaakkola T. Multi-objective molecule generation using interpretable substructures. In: Proceedings of the 37th International Conference on Machine Learning. vol. 119 of Proceedings of Machine Learning Research. PMLR; 2020. p. 4849–4859. Available from: <https://proceedings.mlr.press/v119/jin20b.html>.

12. RDKit contributors. RDKit open-source cheminformatics software, release 2023.09.6 [software]. Zenodo; 2024. Available from: <https://doi.org/10.5281/zenodo.10793672>.

13. Chemprop developers. Solubility regression example data (regression.csv) [dataset]. Chemprop v2.3.1; 2026. Available from: <https://github.com/chemprop/chemprop/blob/v2.3.1/tests/data/regression.csv>.

14. Paszke A, Gross S, Massa F, Lerer A, Bradbury J, Chanan G, et al. PyTorch: An imperative style, high-performance deep learning library. In: Advances in Neural Information Processing Systems. vol. 32. Curran Associates, Inc.; 2019. p. 8024–8035.

15. Pedregosa F, Varoquaux G, Gramfort A, Michel V, Thirion B, Grisel O, et al. Scikit-learn: Machine learning in Python. J Mach Learn Res. 2011;12:2825–2830.

16. Hurlbert SH. The nonconcept of species diversity: A critique and alternative parameters. Ecology. 1971;52(4):577–586. <https://doi.org/10.2307/1934145>.
