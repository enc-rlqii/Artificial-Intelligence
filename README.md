# Artificial-Intelligence
# Rule-Based AI on the Adult Income Dataset

![Python](https://img.shields.io/badge/python-3.8%2B-blue)
![Dataset](https://img.shields.io/badge/dataset-Adult%20Income-lightgrey)
![Approach](https://img.shields.io/badge/approach-rule--based%20AI-3b5b8c)

Two transparent, rule-based classifiers predict whether a person earns **more than $50K a year**, and are compared on accuracy, fairness and inference cost. Both are applied to the **unmodified** Adult income dataset (48,842 records) and run with **forward** and **backward chaining**.

| System | Description |
|---|---|
| **A** | Hand-written expert system of 11 rules: 4 derive intermediate facts, 7 decide the class |
| **B** | Rule list learned by sequential covering (CN2/RIPPER-style) on the training data |
| **B-blind** | The same learner as B, without the `gender` attribute |
| **Baseline** | Predicts `<=50K` for every record |

## Key findings

- **Accuracy misleads.** 76.1% of records are `<=50K`, so the baseline scores 0.761 while finding no high earners.
- **Different trade-offs.** B is more accurate and precise; A has higher recall and F1.
- **The gender gap is reproduced.** In the data, 10.9% of women and 30.4% of men earn `>50K`; every system has a disparate-impact ratio (DI) well below the conventional 0.8 warning level.
- **Removing gender barely helps.** B-blind matches B on fairness because other attributes, such as relationship and marital status, act as proxies.
- **Chaining changes cost, not decisions.** Forward and backward chaining agree on 100% of test records, but backward chaining evaluates far fewer rules.

## Results

Means ± standard deviations over five stratified 80/20 splits (seeds 0–4); the spread shows stability, not significance.

**Performance** (`>50K` is the positive class)

| Model | Accuracy | Precision | Recall | F1 | Balanced acc. |
|---|---|---|---|---|---|
| Baseline | 0.761 | 0.000 | 0.000 | 0.000 | 0.500 |
| **A** (expert) | 0.824 ± 0.003 | 0.618 ± 0.007 | **0.696 ± 0.013** | **0.654 ± 0.008** | **0.780 ± 0.006** |
| **B** (learned) | 0.839 ± 0.009 | **0.779 ± 0.055** | 0.473 ± 0.110 | 0.578 ± 0.070 | 0.714 ± 0.043 |
| **B-blind** | **0.840 ± 0.008** | 0.776 ± 0.055 | 0.482 ± 0.109 | 0.585 ± 0.066 | 0.717 ± 0.042 |

**Fairness by gender** (SPD = P(ŷ=1|F) − P(ŷ=1|M); DI = P(ŷ=1|F) / P(ŷ=1|M); EOD = TPR(F) − TPR(M); the data's own ratio is 0.36)

| Model | Selection F | Selection M | SPD | DI | EOD |
|---|---|---|---|---|---|
| A | 0.115 | 0.345 | −0.230 | 0.333 | −0.123 |
| B | 0.080 | 0.181 | −0.101 | 0.444 | 0.036 |
| B-blind | 0.081 | 0.185 | −0.105 | 0.435 | 0.030 |

**Inference cost (RQ4)**: mean rule evaluations per record; decisions identical in all cases

| Model | Forward | Backward | Saving |
|---|---|---|---|
| A | 18.7 | 6.7 | 64% |
| B | 19.4 | 15.7 | 19% |
| B-blind | 19.9 | 16.0 | 19% |

### Figures

<p align="center">
  <img width="350" height="500" alt="Experiment workflow" src="https://github.com/user-attachments/assets/3482e29f-e8b3-43d5-bff7-f4471b930845"><br>
  <em>Figure 1. Experiment workflow.</em>
</p>

<p align="center">
  <img width="400" height="300" alt="Precision, recall and F1 against number of learned rules" src="https://github.com/user-attachments/assets/3708d9db-d2b6-4ab1-b409-3a7ad6fec6d5"><br>
  <em>Figure 2. Precision, recall and F1 as the first K learned rules are used (RQ2): precision stays high while recall builds gradually.</em>
</p>

<p align="center">
  <img width="450" height="300" alt="Share of each gender classed as above 50K" src="https://github.com/user-attachments/assets/fc772354-9388-4f98-972d-85800160a9f1"><br>
  <em>Figure 3. Share of women and men classed as <code>&gt;50K</code>, in the data and by each system.</em>
</p>

## Method in brief

1. **Data.** `adult.csv` is used as supplied; `?` stays as a category value.
2. **Split.** Five stratified 80/20 reference/test splits with fixed seeds.
3. **Algorithm A.** Hand-written rules: some derive helper facts (`HIGH_EDU`, `PROF_ROLE`, ...), others assign a class, with priorities resolving conflicts.
4. **Algorithm B.** Sequential covering for `>50K`. Conditions are `column == value` or `column <= t` / `> t` at decile thresholds. Each rule is grown greedily by Laplace precision, (p+1)/(p+n+2), with at most four conditions and more than 300 covered records per condition. A rule is kept if its score is at least 0.5, and its covered records are then removed.
5. **Inference.** **Forward chaining** (data-driven) fires rules until nothing new appears; **backward chaining** (goal-driven) tries class rules by priority, proves premises recursively and returns a proof. A record matching no class rule defaults to `<=50K`.
6. **Evaluation.** Accuracy, precision, recall, F1, balanced accuracy; SPD, DI, EOD by gender; scores against the number of learned rules (RQ2); rule evaluations per record (RQ4).

## Research questions

- **RQ1.** How do the expert and learned systems compare on accuracy, precision, recall and F1?
- **RQ2.** How many learned rules are needed before performance levels off?
- **RQ3.** Do the systems reproduce the gender gap, and does removing `gender` reduce it?
- **RQ4.** Do forward and backward chaining give the same decisions, and how do their costs compare?

## Getting started

Requires Python 3.8+ with `numpy`, `pandas` and `matplotlib` (`pip install numpy pandas matplotlib`).

```bash
python rule_based_income.py adult.csv    # runs the experiment, writes results.json
python make_figure.py                    # rebuilds the three figures from results.json
python rule_based_income.py sample_adult_500.csv   # quick test on 500 rows
```

Optional arguments: a minimum-coverage value after the data path (default 300), and `--tune` to try 30, 100, 300 and 600 on a validation split.

```
.
├── adult.csv                 # dataset (unmodified)
├── sample_adult_500.csv      # 500-row sample for quick tests
├── rule_based_income.py      # rules, inference engines, experiment
├── make_figure.py            # builds the figures from results.json
├── results.json              # experiment output
├── fig1_workflow.png, fig2_rule_count.png, fig3_gender.png
└── README.md
```

## Limitations

- Hold-out splits of one dataset: standard deviations show stability, not statistical significance.
- Fairness is measured for gender only; a DI below 0.8 is a conventional warning level, not a legal test.
- B's rule lists vary between splits (12–22 rules across the five seeds), and no pruning is applied.

## Data source and licence

Adult (Census Income) dataset, UCI Machine Learning Repository (Becker and Kohavi, 1996). Add a licence (for example MIT) before publishing, and check the dataset's terms allow redistribution if you include `adult.csv`.
