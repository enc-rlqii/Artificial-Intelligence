"""Rule-based AI on the Adult Income dataset.

Algorithm A : hand-written (expert) production rules, run by forward chaining.
Algorithm B : rules learned by sequential covering (CN2/RIPPER-style), run by the same engine.
Both are also run with BACKWARD chaining (goal-driven) to answer RQ4.

Usage:  python rule_based_income.py [path/to/adult.csv] [min_coverage=100]
        (sample file: python rule_based_income.py sample_adult_500.csv 8)
Output: results.json plus a printed summary.
"""
import sys, json
from collections import namedtuple
import numpy as np
import pandas as pd

DATA = sys.argv[1] if len(sys.argv) > 1 else "adult.csv"
MIN_COV = int(sys.argv[2]) if len(sys.argv) > 2 else 100   # min records a rule must cover
SEEDS = [0, 1, 2, 3, 4]                 # five random 70/30 stratified splits
K_LIST = [1, 2, 4, 8, 16, 24, 32, 48, 64]   # rule-set sizes for RQ2
POS, NEG = "CLASS=>50K", "CLASS=<=50K"
Rule = namedtuple("Rule", "name conds then prio")  # IF all conds THEN fact (higher prio wins)

# ---------------------------------------------------------------- 1. DATA PREPARATION
BINS = {  # numeric attribute -> (bin edges, labels); bins are right-inclusive
    "age": ([0, 24, 34, 44, 54, 200], ["<25", "25-34", "35-44", "45-54", "55+"]),
    "educational-num": ([0, 8, 9, 12, 13, 16], ["Below-HS", "HS", "College-Assoc", "Bachelors", "Postgrad"]),
    "hours-per-week": ([0, 34, 40, 50, 200], ["<35", "35-40", "41-50", ">50"]),
    "capital-gain": ([-1, 0, 4999, 1e9], ["none", "1-4999", "5000+"]),
    "capital-loss": ([-1, 0, 1e9], ["none", "some"]),
}
CATS = ["workclass", "marital-status", "occupation", "relationship", "gender"]


def load(path):
    df = pd.read_csv(path, skipinitialspace=True).replace("?", "Unknown")  # missing -> its own fact
    y = (df["income"].str.strip().str.rstrip(".") == ">50K").astype(int).to_numpy()
    F = pd.DataFrame({a: pd.cut(df[a], e, labels=l).astype(str) for a, (e, l) in BINS.items()})
    for a in CATS:
        F[a] = df[a].astype(str)
    return df, F, y


def matrix(F, cols):  # boolean matrix: one column per "attribute=value" fact
    return np.column_stack([(F[c.split("=", 1)[0]] == c.split("=", 1)[1]).to_numpy() for c in cols])


def split(y, seed, frac=0.7):  # stratified hold-out split
    rng, tr = np.random.default_rng(seed), np.zeros(len(y), bool)
    for c in (0, 1):
        idx = rng.permutation(np.where(y == c)[0])
        tr[idx[:int(len(idx) * frac)]] = True
    return tr, ~tr


# ---------------------------------------------------------------- 2. INFERENCE ENGINE
def forward_chain(rules, facts):
    """Data-driven: fire rules until no new fact appears; highest-priority class rule wins."""
    wm, fired, tests, changed = set(facts), set(), 0, True
    while changed:
        changed = False
        for r in rules:
            if r.name in fired:
                continue
            tests += 1
            if r.conds <= wm:
                fired.add(r.name), wm.add(r.then)
                changed = True
    win = [r for r in rules if r.name in fired and r.then.startswith("CLASS=")]
    label = int(max(win, key=lambda r: r.prio).then == POS) if win else 0  # default: <=50K
    return label, tests


def backward_chain(rules, facts):
    """Goal-driven: try class rules by priority; prove each premise recursively. Returns proof."""
    heads, memo, cnt = {}, {}, [0]
    for r in rules:
        if not r.then.startswith("CLASS="):
            heads.setdefault(r.then, []).append(r)

    def prove_rule(r):
        cnt[0] += 1
        proof = [r.name]
        for c in sorted(r.conds):
            sub = prove(c)
            if sub is None:
                return None
            proof += sub
        return proof

    def prove(goal):
        if goal in facts:
            return []
        if goal not in memo:
            memo[goal] = None
            for r in heads.get(goal, []):
                p = prove_rule(r)
                if p is not None:
                    memo[goal] = p
                    break
        return memo[goal]

    for r in sorted((r for r in rules if r.then.startswith("CLASS=")), key=lambda r: -r.prio):
        p = prove_rule(r)
        if p is not None:
            return int(r.then == POS), cnt[0], p
    return 0, cnt[0], ["DEFAULT"]


def run(rules, recs, mode):
    out = [forward_chain(rules, f) if mode == "fc" else backward_chain(rules, f)[:2] for f in recs]
    return np.array([o[0] for o in out]), float(np.mean([o[1] for o in out]))


# ---------------------------------------------------------------- 3. ALGORITHM A (EXPERT RULES)
def R(name, conds, then, prio=0):
    return Rule(name, frozenset(conds), then, prio)


EXPERT = (
    [R("D1", ["educational-num=Bachelors"], "HIGH_EDU"), R("D2", ["educational-num=Postgrad"], "HIGH_EDU"),
     R("D3", ["occupation=Exec-managerial"], "PROF_ROLE"), R("D4", ["occupation=Prof-specialty"], "PROF_ROLE"),
     R("D5", ["hours-per-week=41-50"], "LONG_HOURS"), R("D6", ["hours-per-week=>50"], "LONG_HOURS"),
     R("D7", ["age=35-44"], "EXPERIENCED"), R("D8", ["age=45-54"], "EXPERIENCED"), R("D9", ["age=55+"], "EXPERIENCED")]
    + [R("C1", ["capital-gain=5000+"], POS, 90),
       R("C2", ["age=<25"], NEG, 80),
       R("C3", ["educational-num=Below-HS", "capital-gain=none"], NEG, 70),
       R("C4", ["HIGH_EDU", "marital-status=Married-civ-spouse", "EXPERIENCED"], POS, 60),
       R("C5", ["PROF_ROLE", "marital-status=Married-civ-spouse"], POS, 55),
       R("C6", ["HIGH_EDU", "PROF_ROLE", "LONG_HOURS"], POS, 50),
       R("C7", ["marital-status=Married-civ-spouse", "EXPERIENCED", "LONG_HOURS"], POS, 45)])


# ---------------------------------------------------------------- 4. ALGORITHM B (LEARNED RULES)
def learn_rules(X, y, cols, max_rules=64, max_conds=4, min_cov=None, min_prec=0.5):
    """Sequential covering for the >50K class; Laplace precision guides greedy rule growth."""
    min_cov = min_cov or MIN_COV
    Xf, yb, alive, rules = X.astype(np.float32), (y == 1), np.ones(len(y), bool), []
    while len(rules) < max_rules and (alive & yb).sum() >= min_cov:
        mask, conds = alive.copy(), []
        while len(conds) < max_conds:
            pos = Xf.T @ (mask & yb).astype(np.float32)
            tot = Xf.T @ mask.astype(np.float32)
            lap = (pos + 1) / (tot + 2)
            lap[tot < min_cov] = -1
            lap[conds] = -1
            j = int(lap.argmax())
            if lap[j] <= ((mask & yb).sum() + 1) / (mask.sum() + 2):
                break  # no condition improves the rule
            conds.append(j)
            mask &= X[:, j]
        if not conds or ((mask & yb).sum() + 1) / (mask.sum() + 2) < min_prec:
            break
        rules.append(Rule(f"L{len(rules) + 1}", frozenset(cols[j] for j in conds), POS, 1000 - len(rules)))
        alive &= ~mask  # separate-and-conquer: drop covered records
    return rules


# ---------------------------------------------------------------- 5. METRICS
def metrics(y, p):
    tp, fp = ((y == 1) & (p == 1)).sum(), ((y == 0) & (p == 1)).sum()
    fn, tn = ((y == 1) & (p == 0)).sum(), ((y == 0) & (p == 0)).sum()
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(acc=(tp + tn) / len(y), prec=prec, rec=rec,
                f1=2 * prec * rec / max(prec + rec, 1e-9), bal=(rec + tn / max(tn + fp, 1)) / 2)


def fairness(y, p, fem):  # fem: True for Female records
    sf, sm = p[fem].mean(), p[~fem].mean()
    tf, tm = p[fem & (y == 1)].mean(), p[~fem & (y == 1)].mean()
    return dict(sel_f=sf, sel_m=sm, spd=sf - sm, di=sf / sm if sm else float("nan"), tpr_f=tf, tpr_m=tm, eod=tf - tm)


def covered(rules, Xt, col_index):  # vectorised "any rule matches" (valid: all learned rules predict >50K)
    return [np.all(Xt[:, [col_index[c] for c in r.conds]], axis=1) for r in rules]


# ---------------------------------------------------------------- 6. EXPERIMENT
def main():
    df, F, y = load(DATA)
    cols = sorted({a + "=" + v for a in F.columns for v in F[a].unique()})
    cols_blind = [c for c in cols if not c.startswith("gender=")]
    X, idx = matrix(F, cols), {c: i for i, c in enumerate(cols)}
    recs = [frozenset(t) for t in zip(*[(a + "=" + F[a]).tolist() for a in F.columns])]
    fem = (df["gender"] == "Female").to_numpy()
    out = {"data": {"n": len(df), "pos_rate": float(y.mean()), "n_facts": len(cols),
                    "female_n": int(fem.sum()), "female_pos": float(y[fem].mean()), "male_pos": float(y[~fem].mean()),
                    "unknown": {c: int((df[c] == "Unknown").sum()) for c in ["workclass", "occupation", "native-country"]}},
           "runs": [], "k_curve": {}}
    for seed in SEEDS:
        tr, te = split(y, seed)
        yt, te_recs = y[te], [recs[i] for i in np.where(te)[0]]
        models = {"A": EXPERT,
                  "B": learn_rules(X[tr], y[tr], cols),
                  "B-blind": learn_rules(X[tr][:, [idx[c] for c in cols_blind]], y[tr], cols_blind)}
        run_out = {"seed": seed, "n_rules": {k: len(v) for k, v in models.items()}}
        run_out["baseline"] = metrics(yt, np.zeros(len(yt), int))
        for name, rules in models.items():
            p_fc, c_fc = run(rules, te_recs, "fc")
            p_bc, c_bc = run(rules, te_recs, "bc")
            run_out[name] = dict(metrics(yt, p_fc), **fairness(yt, p_fc, fem[te]),
                                 agree=float((p_fc == p_bc).mean()), cost_fc=c_fc, cost_bc=c_bc)
        # RQ2: accuracy/F1/recall against number of learned rules (prefixes of the ordered list)
        cov = covered(models["B"], X[te], idx)
        for k in K_LIST:
            p = np.any(cov[:k], axis=0).astype(int) if cov else np.zeros(len(yt), int)
            out["k_curve"].setdefault(str(k), []).append(metrics(yt, p))
        if seed == SEEDS[0]:
            out["rules_B"] = [f"IF {' AND '.join(sorted(r.conds))} THEN >50K" for r in models["B"]]
            out["rules_B_blind"] = [f"IF {' AND '.join(sorted(r.conds))} THEN >50K" for r in models["B-blind"]]
            out["rules_A"] = [f"{r.name} (prio {r.prio}): IF {' AND '.join(sorted(r.conds))} THEN {r.then}" for r in EXPERT]
            ex = list(np.where(te & (y == 0))[0][:1]) + list(np.where(te & (y == 1))[0][:2])  # 1 low, 2 high
            out["proofs"] = [dict(facts=sorted(recs[i]), true=int(y[i]),
                                  A=backward_chain(EXPERT, recs[i])[2], B=backward_chain(models["B"], recs[i])[2])
                             for i in ex]
        out["runs"].append(run_out)
        print(f"seed {seed}: " + " | ".join(f"{m} acc={run_out[m]['acc']:.3f} f1={run_out[m]['f1']:.3f}"
                                            for m in models) + f" | rules B={len(models['B'])}")
    json.dump(out, open("results.json", "w"), indent=1, default=float)
    print("saved results.json")


if __name__ == "__main__":
    main()
