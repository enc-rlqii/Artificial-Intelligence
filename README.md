
# Artificial-Intelligence
# Rule-Based AI on the Adult Income Dataset

Two transparent, rule-based classifiers predict whether a person earns **more than $50K a year**, and are compared on accuracy, fairness and inference cost.

![Python](https://img.shields.io/badge/python-3.8%2B-blue)
![Dataset](https://img.shields.io/badge/dataset-Adult%20Income-lightgrey)
![Approach](https://img.shields.io/badge/approach-rule--based%20AI-3b5b8c)

Rule-based AI produces decisions that can be read and explained. This project applies two rule-based systems to the **unmodified** Adult income dataset (48,842 records) and runs both with **forward chaining** and **backward chaining**.

| System | Description |
|---|---|
| **A** | A hand-written expert system of 16 production rules: 9 rules that derive intermediate facts and 7 that decide the class |
| **B** | A rule list learned by sequential covering (CN2/RIPPER-style) on the training data |
| **B-blind** | The same learner as B, with the `gender` attribute removed |
| **Baseline** | Predicts `<=50K` for every record |

## Key findings

- **Accuracy is misleading.** 76.1% of records are `<=50K`, so the baseline already scores 0.761 accuracy while finding no high earners.
- **A and B make different trade-offs.** B is more accurate and precise; A has the higher recall and F1.
- **Gender disparity is reproduced.** In the data, 10.9% of women and 30.4% of men earn `>50K`. All systems have a disparate-impact ratio far below the conventional 0.8 warning level.
- **Removing gender barely helps.** B-blind scores almost the same as B on fairness, because other attributes such as relationship and marital status act as proxies.
- **Chaining strategy does not change decisions.** Forward and backward chaining agree on 100% of test records, but backward chaining evaluates far fewer rules.

## Results

Means ± standard deviations over five stratified 70/30 splits (seeds 0–4). The spread shows stability; it is not a significance test.

### Performance (`>50K` is the positive class)

| Model | Accuracy | Precision | Recall | F1 | Balanced acc. |
|---|---|---|---|---|---|
| Baseline | 0.761 | 0.000 | 0.000 | 0.000 | 0.500 |
| **A** (expert) | 0.824 ± 0.003 | 0.619 ± 0.006 | **0.696 ± 0.011** | **0.655 ± 0.008** | **0.780 ± 0.006** |
| **B** (learned) | **0.844 ± 0.004** | **0.762 ± 0.012** | 0.505 ± 0.036 | 0.607 ± 0.022 | 0.728 ± 0.014 |
| **B-blind** | 0.844 ± 0.003 | 0.763 ± 0.019 | 0.507 ± 0.041 | 0.608 ± 0.024 | 0.729 ± 0.016 |

### Fairness by gender

SPD = P(ŷ=1 | F) − P(ŷ=1 | M). DI = P(ŷ=1 | F) / P(ŷ=1 | M). EOD = TPR(F) − TPR(M). In the data itself the female/male ratio is 0.36.

| Model | Selection rate (F) | Selection rate (M) | SPD | DI | EOD |
|---|---|---|---|---|---|
| A | 0.115 | 0.345 | −0.229 | 0.335 | −0.127 |
| B | 0.073 | 0.201 | −0.127 | 0.366 | −0.030 |
| B-blind | 0.075 | 0.201 | −0.126 | 0.374 | −0.023 |

### Inference cost (RQ4): mean rule evaluations per record

| Model | Forward chaining | Backward chaining | Decisions identical |
|---|---|---|---|
| A | 28.2 | 9.6 | Yes (100%) |
| B | 46.3 | 37.1 | Yes (100%) |
| B-blind | 46.8 | 37.5 | Yes (100%) |

### Figures

<p align="center">
  <img width="600" height="300" alt="fig1_workflow" src="https://github.com/user-attachments/assets/3482e29f-e8b3-43d5-bff7-f4471b930845" alt="Experiment workflow"><br>
  <em>Figure 1. Experiment workflow.</em>
</p>

<p align="center">
  <img width="400" height="300" alt="fig2_rule_count" src="https://github.com/user-attachments/assets/3708d9db-d2b6-4ab1-b409-3a7ad6fec6d5" alt="Precision, recall and F1 against number of learned rules"><br>
  <em>Figure 2. Precision, recall and F1 as the first K learned rules are used (RQ2). Precision stays high while recall builds up gradually.</em>
</p>

<p align="center">
  <img width="450" height="300" alt="fig3_gender" src="https://github.com/user-attachments/assets/fc772354-9388-4f98-972d-85800160a9f1" alt ="Share of each gender classed as above 50K"><br>
  <em>Figure 3. Share of women and men classed as `>50K`, in the data and by each system.</em>
</p>

## Method in brief

1. **Data.** `adult.csv` is used as supplied. Missing values (`?`) become their own fact, `Unknown`.
2. **Facts.** Numeric attributes (age, education years, hours per week, capital gain and loss) are discretised into fixed bins. Every `attribute=value` pair is a boolean fact, giving 58 facts in total.
3. **Split.** Five random stratified 70/30 train/test splits.
4. **Algorithm A.** Hand-written rules. Some derive intermediate facts (for example `HIGH_EDU`, `PROF_ROLE`) and others assign a class, with priorities deciding conflicts.
5. **Algorithm B.** Sequential covering for the `>50K` class. Each rule is grown greedily by Laplace precision, and covered records are removed before the next rule is learned. A rule must cover at least `min_coverage` records (default 100) and have at least 0.5 precision.
6. **Inference.** Each rule set is run with **forward chaining** (data-driven, fires rules until no new fact appears) and **backward chaining** (goal-driven, tries class rules by priority and proves premises recursively, returning a proof). Any record matching no class rule defaults to `<=50K`.
7. **Evaluation.** Accuracy, precision, recall, F1 and balanced accuracy; SPD, DI and EOD by gender; precision, recall and F1 against the number of learned rules (RQ2); and rule evaluations per record for each engine (RQ4).

## Repository structure

```
.
├── adult.csv                 # Adult income dataset (unmodified)
├── rule_based_income.py      # Rules, inference engines, experiment
├── make_figures.py           # Builds the three figures from results.json
├── results.json              # Output of the experiment
├── fig1_workflow.png
├── fig2_rule_count.png
├── fig3_gender.png
└── README.md
```

## Getting started

### Requirements

- Python 3.8+
- `numpy`, `pandas`, `matplotlib`

```bash
pip install numpy pandas matplotlib
```

### Run the experiment

```bash
python rule_based_income.py adult.csv 100
```

The two arguments are the path to the data and the minimum coverage per learned rule; both are optional (defaults: `adult.csv` and `100`). The script prints a per-seed summary and writes `results.json`.

### Rebuild the figures

```bash
python make_figures.py
```

This reads `results.json` and writes `fig1_workflow.png`, `fig2_rule_count.png` and `fig3_gender.png`.

## Research questions

- **RQ1.** How do the expert and learned rule systems compare on accuracy, precision, recall and F1?
- **RQ2.** How many learned rules are needed before performance levels off?
- **RQ3.** Do the systems reproduce the gender gap in the data, and does removing `gender` reduce it?
- **RQ4.** Do forward and backward chaining give the same decisions, and how do their costs compare?

## Notes and limitations

- Results are from hold-out splits of one dataset; the standard deviations show stability across splits, not statistical significance.
- Fairness measures are computed for gender only, and a DI below 0.8 is a conventional warning level, not a legal test.
- The learned rule lists vary between splits (B has 36–46 rules across the five seeds).

## Data source

The Adult (Census Income) dataset is from the UCI Machine Learning Repository (Becker and Kohavi, 1996).

## Licence

Add a licence of your choice (for example MIT) before publishing. Check that the dataset's terms allow redistribution if you include `adult.csv`.
