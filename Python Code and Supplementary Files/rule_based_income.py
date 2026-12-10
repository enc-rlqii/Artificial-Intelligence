#Rule-based AI on the Adult Income dataset (research-paper code).

#Algorithm A : hand-written (expert) production rules, 11 rules (Table 1 of the paper).
#Algorithm B : ordered rule list learned by sequential covering (CN2/RIPPER-style).
#B-blind     : the same learner with the gender attribute withheld.
#Both rule bases are run with FORWARD chaining (data-driven) and BACKWARD chaining
#(goal-driven) by one inference engine, which answers RQ4.

#Libraries: pandas, NumPy (and matplotlib in make_figure.py) only, all on the course list.
#Models   : rule-based / symbolic AI and sequential covering (a classic ML rule learner);
           #no deep learning.

#Usage : python rule_based_income.py [path/to/adult.csv] [min_cov] [--tune]
        #python rule_based_income.py sample_adult_500.csv      (quick test on 500 rows)
#Output: results.json plus a printed summary.

import sys, json
from collections import namedtuple
import numpy as np
import pandas as pd

# ------------------------------------------------------------------ settings
args = [a for a in sys.argv[1:] if not a.startswith("--")]
DATA = args[0] if args else "adult.csv"
TUNE = "--tune" in sys.argv
SEEDS = [0, 1, 2, 3, 4]                       # five stratified random splits (fixed seeds: reruns are identical)
TEST_FRAC = 0.2                               # 80% reference (training) set, 20% test set
K_LIST = [1, 2, 3, 4, 6, 8, 10, 12, 16, 24]   # rule-set sizes scored for RQ2
MIN_COV_GRID = [30, 100, 300, 600]            # candidates tried on a validation split
POS, NEG = "CLASS=>50K", "CLASS=<=50K"
NUMERIC = ["age", "educational-num", "capital-gain", "capital-loss", "hours-per-week"]
# fnlwgt (a census sampling weight) is deliberately not offered to the learner
Rule = namedtuple("Rule", "name tests needs then prio")
# tests = conditions on the raw record, e.g. ("age", ">=", 35); needs = derived facts that must
# already be known; then = the fact the rule adds; higher prio wins when class rules disagree.


# ================================================================== 1. IMPORT THE DATASET (Step 1)
def load_data(path):
    """adult.csv is used exactly as supplied: no rows removed, '?' left as a category value."""
    df = pd.read_csv(path, skipinitialspace=True)
    y = (df["income"].str.strip().str.rstrip(".") == ">50K").astype(int).to_numpy()
    return df, y


def split(y, seed, test_frac=TEST_FRAC):
    """Stratified hold-out split: both parts keep the same share of high earners."""
    rng, tr = np.random.default_rng(seed), np.zeros(len(y), bool)
    for c in (0, 1):
        idx = rng.permutation(np.where(y == c)[0])
        tr[idx[:int(round(len(idx) * (1 - test_frac)))]] = True
    return tr, ~tr


# ================================================================== 2. MAP FEATURES (Step 2)
def test_mask(df, test):
    """Boolean column saying which records satisfy one condition (column, operator, value)."""
    col, op, val = test
    x = df[col]
    if op == "in":
        return x.isin(val).to_numpy()
    return {"==": lambda: x == val, "<=": lambda: x <= val, ">": lambda: x > val,
            ">=": lambda: x >= val, "<": lambda: x < val}[op]().to_numpy()


def rule_matrix(df, rules):
    """records x rules matrix: does the raw-data part of each rule hold for each record?
    The derived-fact part (needs) is handled by the inference engine at run time."""
    M = np.ones((len(df), len(rules)), bool)
    for j, r in enumerate(rules):
        for t in r.tests:
            M[:, j] &= test_mask(df, t)
    return M


# ================================================================== 3. INFERENCE ENGINE (Step 3)
def forward_chain(rules, ok):
    """FORWARD chaining (data-driven). Working memory starts empty; every rule whose data tests
    and required facts hold fires and adds its conclusion; repeat until nothing new appears.
    The highest-priority class rule wins; no class rule means the default '<=50K'.
    Returns (label, number of rule evaluations)."""
    wm, fired, tests, changed = set(), set(), 0, True
    while changed:
        changed = False
        for j, r in enumerate(rules):
            if j in fired:
                continue
            tests += 1
            if ok[j] and r.needs <= wm:
                fired.add(j), wm.add(r.then)
                changed = True
    win = [rules[j] for j in fired if rules[j].then.startswith("CLASS=")]
    return int(max(win, key=lambda r: r.prio).then == POS) if win else 0, tests


def backward_chain(rules, ok):
    """BACKWARD chaining (goal-driven). Try the class rules from highest priority; to use a
    rule, prove each required fact recursively from the rules that conclude it. It stops at the
    first class rule it proves and returns the proof (the rules used).
    Returns (label, number of rule evaluations, proof)."""
    heads, memo, cnt = {}, {}, [0]
    for j, r in enumerate(rules):
        if not r.then.startswith("CLASS="):
            heads.setdefault(r.then, []).append(j)

    def prove_rule(j):
        cnt[0] += 1
        if not ok[j]:
            return None
        proof = [rules[j].name]
        for fact in sorted(rules[j].needs):
            sub = prove(fact)
            if sub is None:
                return None
            proof += sub
        return proof

    def prove(goal):
        if goal not in memo:
            memo[goal] = None
            for j in heads.get(goal, []):
                p = prove_rule(j)
                if p is not None:
                    memo[goal] = p
                    break
        return memo[goal]

    for j in sorted((j for j, r in enumerate(rules) if r.then.startswith("CLASS=")),
                    key=lambda j: -rules[j].prio):
        p = prove_rule(j)
        if p is not None:
            return int(rules[j].then == POS), cnt[0], p
    return 0, cnt[0], ["DEFAULT"]


def run_engine(rules, M, mode):
    """Classify every record in M (from rule_matrix) with the chosen engine."""
    out = [forward_chain(rules, m) if mode == "fc" else backward_chain(rules, m)[:2] for m in M]
    return np.array([o[0] for o in out]), float(np.mean([o[1] for o in out]))


# ================================================================== 3a. ALGORITHM A: EXPERT RULES
def R(name, tests, then, prio=0, needs=()):
    return Rule(name, tuple(tests), frozenset(needs), then, prio)


# Reason for each rule: the expert's belief about what drives income (Table 1 of the paper).
# D rules derive helper concepts; C rules decide the class. Gender and relationship are not used.
EXPERT = [
    R("D1", [("educational-num", ">=", 13)], "HIGH_EDU"),                              # degree-level education
    R("D2", [("occupation", "in", ["Exec-managerial", "Prof-specialty"])], "PROF_ROLE"),  # senior role
    R("D3", [("hours-per-week", ">", 40)], "LONG_HOURS"),                              # long working week
    R("D4", [("age", ">=", 35)], "EXPERIENCED"),                                       # career experience
    R("C1", [("capital-gain", ">=", 5000)], POS, 90),                                  # strong evidence first
    R("C2", [("age", "<", 25)], NEG, 80),                                              # block false positives:
    R("C3", [("educational-num", "<=", 8), ("capital-gain", "==", 0)], NEG, 70),       # low-income cases checked early
    R("C4", [("marital-status", "==", "Married-civ-spouse")], POS, 60, ["HIGH_EDU", "EXPERIENCED"]),
    R("C5", [("marital-status", "==", "Married-civ-spouse")], POS, 55, ["PROF_ROLE"]),
    R("C6", [], POS, 50, ["HIGH_EDU", "PROF_ROLE", "LONG_HOURS"]),
    R("C7", [("marital-status", "==", "Married-civ-spouse")], POS, 45, ["EXPERIENCED", "LONG_HOURS"]),
]


# ================================================================== 3b. ALGORITHM B: LEARNED RULES
def candidate_conditions(df, blind=False):
    """Every condition the learner may use: 'column == value' for each categorical value
    (including '?') and 'column <= t' / 'column > t' for numeric columns, with thresholds at the
    deciles (quartiles of the non-zero values for capital gain and loss, which are mostly zero).
    Reason: simple, readable conditions that a person can check by eye."""
    cands = []
    for col in df.select_dtypes(exclude="number").columns:
        if col == "income" or (blind and col == "gender"):
            continue
        cands += [(col, "==", v) for v in sorted(df[col].unique())]
    for col in NUMERIC:
        x = df[col]
        if col.startswith("capital"):
            nz = x[x > 0]
            ts = np.quantile(nz, [.25, .5, .75]) if len(nz) else []
        else:
            ts = np.quantile(x, np.arange(.1, 1.0, .1))
        for t in sorted(set(float(t) for t in ts)):
            cands += [(col, "<=", t), (col, ">", t)]
    return cands


def learn_rules(df, y, cands, min_cov, max_rules=64, max_conds=4, min_score=0.5):
    """SEQUENTIAL COVERING for the '>50K' class (separate-and-conquer).
    1 start an empty rule on all remaining records;
    2 grow it by adding the condition with the highest Laplace precision (p+1)/(p+n+2),
      where p, n are the positive and negative records it covers (the +1/+2 stops tiny, lucky
      rules scoring perfectly); each condition must cover more than min_cov remaining records;
    3 stop growing when no condition improves the score, or at four conditions (keeps rules readable);
      allow one threshold per column and direction;
    4 keep the rule if its score is at least 0.5, otherwise stop learning;
    5 remove the records the rule covers, and repeat until 64 rules or none qualifies.
    No pruning is applied."""
    X = np.column_stack([test_mask(df, c) for c in cands])
    Xf, yb = X.astype(np.float32), (y == 1)
    keys = [(c[0], c[1]) for c in cands]
    alive, rules = np.ones(len(y), bool), []
    while len(rules) < max_rules:
        mask, chosen, used = alive.copy(), [], set()
        while len(chosen) < max_conds:
            pos = Xf.T @ (mask & yb).astype(np.float32)
            tot = Xf.T @ mask.astype(np.float32)
            lap = (pos + 1) / (tot + 2)
            lap[tot <= min_cov] = -1
            for j, k in enumerate(keys):          # one threshold per column and direction
                if k in used:
                    lap[j] = -1
            j = int(lap.argmax())
            if lap[j] <= ((mask & yb).sum() + 1) / (mask.sum() + 2):
                break                              # no condition improves the rule
            chosen.append(j), used.add(keys[j])
            mask &= X[:, j]
        if not chosen or ((mask & yb).sum() + 1) / (mask.sum() + 2) < min_score:
            break
        rules.append(Rule(f"L{len(rules) + 1}", tuple(cands[j] for j in chosen), frozenset(),
                          POS, 1000 - len(rules)))
        alive &= ~mask
    return rules


def select_min_cov(df_ref, y_ref, grid=MIN_COV_GRID, seed=0):
    """Pick min_cov on an 80/20 validation split of the reference set (never the test set)."""
    tr, va = split(y_ref, seed)
    cands, scores = candidate_conditions(df_ref[tr]), {}
    for mc in grid:
        rules = learn_rules(df_ref[tr], y_ref[tr], cands, mc)
        p = predict_any(rules, rule_matrix(df_ref[va], rules), len(y_ref[va]))
        scores[mc] = metrics(y_ref[va], p)["f1"]
    return scores


def rule_text(r):
    f = lambda t: f"{t[0]} in {{{', '.join(t[2])}}}" if t[1] == "in" else f"{t[0]} {t[1]} {t[2]:g}" \
        if not isinstance(t[2], str) else f"{t[0]} = {t[2]}"
    conds = [f(t) for t in r.tests] + sorted(r.needs)
    return f"{r.name}: IF {' AND '.join(conds)} THEN {r.then.replace('CLASS=', '')}"


def predict_any(rules, M, n):
    """Learned rules all predict '>50K', so a record is '>50K' if any rule matches."""
    return M.any(axis=1).astype(int) if rules else np.zeros(n, int)


# ================================================================== 5. EVALUATION METRICS (Step 5)
def metrics(y, p):
    """Accuracy, precision, recall, F1 and balanced accuracy from TP, FP, FN, TN.
    Accuracy alone misleads (76.1% of records are '<=50K'), so precision and recall describe the
    '>50K' class, F1 balances them, and balanced accuracy averages the recall of both classes."""
    tp, fp = int(((y == 1) & (p == 1)).sum()), int(((y == 0) & (p == 1)).sum())
    fn, tn = int(((y == 1) & (p == 0)).sum()), int(((y == 0) & (p == 0)).sum())
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(acc=(tp + tn) / len(y), prec=prec, rec=rec, f1=2 * prec * rec / max(prec + rec, 1e-9),
                bal=(rec + tn / max(tn + fp, 1)) / 2, tp=tp, fp=fp, fn=fn, tn=tn)


def fairness(y, p, fem):
    """Group-fairness measures by gender (fem is True for Female records):
    selection rates, SPD = sel_F - sel_M, DI = sel_F / sel_M, EOD = TPR_F - TPR_M."""
    sf, sm = p[fem].mean(), p[~fem].mean()
    tf, tm = p[fem & (y == 1)].mean(), p[~fem & (y == 1)].mean()
    return dict(sel_f=sf, sel_m=sm, spd=sf - sm, di=sf / sm if sm else float("nan"),
                tpr_f=tf, tpr_m=tm, eod=tf - tm)


# ================================================================== 4. TRAIN AND TEST (Steps 4 and 5)
def main():
    df, y = load_data(DATA)
    fem = (df["gender"] == "Female").to_numpy()
    min_cov = int(args[1]) if len(args) > 1 else max(5, round(300 * len(df) / 48842))  # 300 on the full data
    out = {"data": {"n": len(df), "pos_rate": float(y.mean()), "n_pos": int(y.sum()),
                    "female_n": int(fem.sum()), "female_pos": float(y[fem].mean()),
                    "male_pos": float(y[~fem].mean()), "min_cov": min_cov,
                    "missing_marked_?": {c: int((df[c] == "?").sum()) for c in ["workclass", "occupation", "native-country"]}},
           "runs": [], "k_curve": {}}
    if TUNE:
        tr0, _ = split(y, SEEDS[0])
        out["min_cov_validation_f1"] = select_min_cov(df[tr0], y[tr0])
        print("validation F1 by min_cov:", {k: round(v, 3) for k, v in out["min_cov_validation_f1"].items()})
    for seed in SEEDS:
        tr, te = split(y, seed)
        dtr, dte, yt = df[tr], df[te], y[te]
        models = {"A": EXPERT,
                  "B": learn_rules(dtr, y[tr], candidate_conditions(dtr), min_cov),
                  "B-blind": learn_rules(dtr, y[tr], candidate_conditions(dtr, blind=True), min_cov)}
        run_out = {"seed": seed, "n_rules": {k: len(v) for k, v in models.items()},
                   "baseline": metrics(yt, np.zeros(len(yt), int))}
        mats = {k: rule_matrix(dte, v) for k, v in models.items()}
        for name, rules in models.items():
            p_fc, c_fc = run_engine(rules, mats[name], "fc")
            p_bc, c_bc = run_engine(rules, mats[name], "bc")
            run_out[name] = dict(metrics(yt, p_fc), **fairness(yt, p_fc, fem[te]),
                                 agree=float((p_fc == p_bc).mean()), cost_fc=c_fc, cost_bc=c_bc)
        for k in K_LIST:   # RQ2: scores for the first K rules of B's ordered list
            p = predict_any(models["B"][:k], mats["B"][:, :k], len(yt))
            out["k_curve"].setdefault(str(k), []).append(metrics(yt, p))
        if seed == SEEDS[0]:
            out["rules_A"] = [f"{rule_text(r)} [{r.prio}]" if r.then.startswith("CLASS=") else rule_text(r) for r in EXPERT]
            out["rules_B"] = [rule_text(r) for r in models["B"]]
            out["rules_B_blind"] = [rule_text(r) for r in models["B-blind"]]
            pos_i = np.where(te & (y == 1))[0][:2].tolist() + np.where(te & (y == 0))[0][:1].tolist()
            out["proofs"] = []
            for i in pos_i:  # readable proofs from backward chaining
                row = {m: backward_chain(models[m], rule_matrix(df.iloc[[i]], models[m])[0])[2] for m in ("A", "B")}
                out["proofs"].append(dict(record=df.iloc[i].drop("income").to_dict(), true=int(y[i]), **row))
        out["runs"].append(run_out)
        print(f"seed {seed}: " + " | ".join(f"{m} acc={run_out[m]['acc']:.3f} f1={run_out[m]['f1']:.3f}" for m in models)
              + f" | rules {run_out['n_rules']}")
    json.dump(out, open("results.json", "w"), indent=1, default=float)
    print("saved results.json")
    summarise(out)


# ================================================================== 7. DISCUSS THE RESULTS (Step 6)
def summarise(out):
    """Print mean ± SD over the five splits, then the factors that explain the differences."""
    ms = lambda m, k: (np.mean([r[m][k] for r in out["runs"]]), np.std([r[m][k] for r in out["runs"]], ddof=1))
    print("\nmean ± SD over five splits")
    print(f"{'':9}" + "".join(f"{k:>16}" for k in ["acc", "prec", "rec", "f1", "bal"]))
    for m in ["baseline", "A", "B", "B-blind"]:
        print(f"{m:9}" + "".join("{:>9.3f}±{:<6.3f}".format(*ms(m, k)) for k in ["acc", "prec", "rec", "f1", "bal"]))
    print("\nfairness (DI below 0.8 is a warning level; the data's own ratio is "
          f"{out['data']['female_pos'] / out['data']['male_pos']:.2f})")
    for m in ["A", "B", "B-blind"]:
        print(f"{m:9} DI={ms(m, 'di')[0]:.3f}  SPD={ms(m, 'spd')[0]:+.3f}  EOD={ms(m, 'eod')[0]:+.3f}")
    print("\nchaining: agreement and mean rule evaluations per record")
    for m in ["A", "B", "B-blind"]:
        fc, bc = ms(m, "cost_fc")[0], ms(m, "cost_bc")[0]
        print(f"{m:9} agree={ms(m, 'agree')[0]:.1%}  forward={fc:.1f}  backward={bc:.1f}  saving={1 - bc / fc:.0%}")
    a, b = ms("A", "rec")[0], ms("B", "rec")[0]
    print("\nwhat drives the differences: B's rules demand strong evidence, so it is precise "
          f"(precision {ms('B', 'prec')[0]:.3f}) but misses high earners (recall {b:.3f}); A's broader "
          f"rules find more (recall {a:.3f}) at the cost of false positives. Backward chaining saves most "
          "where rules sit in two levels (A) because it derives only the facts it needs.")


if __name__ == "__main__":
    main()
