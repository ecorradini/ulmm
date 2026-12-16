"""
R7 analysis: every index, every logit scale, every generator x K cell, from the routes
stored by index_envelope.py. Post hoc only: no route is re-enumerated here.

Indices on a route list with costs L_1..L_n and Jaccard overlaps s_ij
  count   n
  expH    exp(Shannon entropy of p),   p_i ~ exp(-eta * (L_i - L_min))        [absolute]
                                    or p_i ~ exp(-theta * (L_i / L_min - 1))  [relative]
  rpe     1 / sum_ij p_i p_j s_ij      (similarity-corrected effective number)
  div     1 - mean_{i<j} s_ij          (mean pairwise dissimilarity)
  D       largest pairwise edge-disjoint subfamily
plus the enumeration-free Dial counts ln_eff_strict / ln_eff_loose.

Reported per cell for the task "is this demand redundant (kappa >= 2)?":
  auc        ROC-AUC of the index for kappa >= 2
  ap_spof    average precision of the negated index for kappa = 1
  safe_cov   share of kappa >= 2 demand whose index exceeds the largest value attained at
             kappa = 1, i.e. the share an index can confirm when it is thresholded so as
             never to call a single-street demand redundant
  fr2        (effective-number indices) share of kappa = 1 demand with index >= 2
  spearman   rank correlation with kappa (co-located kappa capped as in the audit)

Outputs (new files only):
  results/index_envelope_replication.csv
  results/index_envelope_temperature.csv
  results/index_envelope_grid.csv
  results/index_envelope_union.csv     (max flow on the union of the routes vs D)
  results/index_envelope_length.csv    (trip length as a confounder)
"""
import pickle
import sys

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from misranking_certificate import max_disjoint

KS = [3, 5, 15]
ETAS = [1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0]
THETAS = [0.0, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]


def probs(costs, mode, val):
    if mode == "abs":
        z = -val * (costs - costs.min())
    else:
        base = costs.min() if costs.min() > 0 else 1.0   # co-located: zero-cost route
        z = -val * (costs - costs.min()) / base
    p = np.exp(z)
    return p / p.sum()


def idx_values(costs, J, mode, val):
    n = len(costs)
    p = probs(costs, mode, val)
    H = -float((p * np.log(np.clip(p, 1e-12, 1))).sum())
    if n == 1:
        return float(np.exp(H)), 1.0
    quad = float(p @ J.astype(float) @ p)
    return float(np.exp(H)), (1.0 / quad if quad > 0 else 1.0)


def div_value(J):
    n = J.shape[0]
    if n == 1:
        return 0.0
    iu = np.triu_indices(n, 1)
    return 1.0 - float(J[iu].astype(float).mean())


def D_value(J):
    n = J.shape[0]
    # edge sets are disjoint iff Jaccard == 0; rebuild disjointness for the bitmask DP
    sets = []
    # represent route i by the set of pairs it conflicts with, so that two routes
    # intersect iff they share a conflict token
    for i in range(n):
        sets.append({(min(i, j), max(i, j)) for j in range(n) if j != i and J[i, j] > 0})
    return max_disjoint(sets) if n else 0


def U_value(routes):
    """Maximum number of edge-disjoint routes in the UNION of the listed routes
    (unit-capacity max flow on the subgraph they span, from their start nodes to their
    end nodes). D <= U <= kappa: any pairwise-disjoint subfamily is a flow in the union,
    and the union is a subgraph of the substrate."""
    if not routes:
        return 0
    H = nx.DiGraph()
    for p in routes:
        for a, b in zip(p[:-1], p[1:]):
            H.add_edge(("n", a), ("n", b), capacity=1)
    S, T = "__S__", "__T__"
    if {p[0] for p in routes} & {p[-1] for p in routes}:
        return 50      # an entry node is an access node: co-located, kappa = infinity (cap 50)
    for a in {p[0] for p in routes}:
        H.add_edge(S, ("n", a))          # no capacity attribute = uncapacitated
    for b in {p[-1] for p in routes}:
        H.add_edge(("n", b), T)
    return int(nx.maximum_flow_value(H, S, T))


def subset_routes(rec, K, eps=None):
    costs = rec["costs"]
    keep = np.arange(len(costs))
    if eps is not None:
        keep = keep[costs <= (1 + eps) * costs.min()]
    return [rec["routes"][i] for i in keep[:K]]


def subset(rec, K, eps=None):
    costs, J = rec["costs"], rec["J"]
    keep = np.arange(len(costs))
    if eps is not None:
        keep = keep[costs <= (1 + eps) * costs.min()]
    keep = keep[:K]
    return costs[keep], J[np.ix_(keep, keep)]


def metrics(x, kappa, fr2=False):
    x = np.asarray(x, float); kappa = np.asarray(kappa)
    y2 = (kappa >= 2).astype(int); y1 = (kappa == 1).astype(int)
    out = dict(n=len(x), base_k1=round(float(y1.mean()), 4))
    if len(np.unique(y2)) < 2:
        return out
    out["auc"] = round(float(roc_auc_score(y2, x)), 4)
    out["ap_spof"] = round(float(average_precision_score(y1, -x)), 4)
    mx = x[y1 == 1].max()
    out["safe_cov"] = round(float((x[y2 == 1] > mx + 1e-12).mean()), 4)
    out["spearman"] = round(float(spearmanr(x, kappa).correlation), 4)
    if fr2:
        out["fr2"] = round(float((x[y1 == 1] >= 2.0).mean()), 4)
        out["miss2"] = round(float((x[y2 == 1] < 2.0).mean()), 4)
    return out


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "results/index_envelope_routes.pkl"
    with open(src, "rb") as f:
        RECS = pickle.load(f)
    print("records", len(RECS))

    # ------------------------------------------------------------ 1. replication
    old = pd.read_csv("results/misranking_certificate_perdemand.csv")
    rows = []
    for r in RECS:
        if r["generator"] != "ipsp_rho4":
            continue
        c, J = subset(r, 15)
        eH, rp = idx_values(c, J, "abs", 1.0)
        rows.append(dict(config=r["config"], city=r["city"], d=r["d"], kappa=r["kappa"],
                         expH=eH, rpe_prime=rp, Li_div=div_value(J), D=D_value(J),
                         Deng_pm=float(len(c))))
    new = pd.DataFrame(rows)
    j = new.merge(old, on=["config", "city", "d"], suffixes=("", "_old"))
    rep = [dict(check="rows_new", value=len(new)), dict(check="rows_old", value=len(old)),
           dict(check="rows_matched", value=len(j))]
    for m in ["expH", "rpe_prime", "Li_div", "D", "Deng_pm", "kappa"]:
        rep.append(dict(check=f"max_abs_dev_{m}", value=float((j[m] - j[f"{m}_old"]).abs().max())))
    env = pd.read_csv("results/certificate_envelope_perdemand.csv")
    erow = []
    for r in RECS:
        if r["config"] != "multi":
            continue
        for K in KS:
            c, J = subset(r, K)
            erow.append(dict(city=r["city"], d=r["d"], generator=r["generator"], K=K, D=D_value(J)))
            if r["generator"] == "yen":
                for eps, g in ((0.10, "eps10"), (0.25, "eps25")):
                    c, J = subset(r, K, eps)
                    erow.append(dict(city=r["city"], d=r["d"], generator=g, K=K, D=D_value(J)))
    ej = pd.DataFrame(erow).merge(env, on=["city", "d", "generator", "K"], suffixes=("", "_old"))
    rep.append(dict(check="envelope_rows_matched", value=len(ej)))
    rep.append(dict(check="envelope_rows_old", value=len(env)))
    rep.append(dict(check="envelope_D_mismatches", value=int((ej.D != ej.D_old).sum())))
    rep = pd.DataFrame(rep)
    rep.to_csv("results/index_envelope_replication.csv", index=False)
    print(rep.to_string(index=False))

    # ------------------------------------------------------------ 2. temperature sweep
    trow = []
    for config in ("single", "multi"):
        recs = [r for r in RECS if r["config"] == config and r["generator"] == "ipsp_rho4"]
        kap = np.array([r["kappa"] for r in recs])
        for mode, grid in (("abs", ETAS), ("rel", THETAS)):
            for val in grid:
                vals = [idx_values(*subset(r, 15), mode, val) for r in recs]
                for name, col in (("expH", 0), ("rpe", 1)):
                    x = np.array([v[col] for v in vals])
                    trow.append(dict(config=config, index=name, scale=mode, value=val,
                                     median=round(float(np.median(x)), 4),
                                     **metrics(x, kap, fr2=True)))
        x = np.array([div_value(subset(r, 15)[1]) for r in recs])
        trow.append(dict(config=config, index="div", scale="none", value=np.nan,
                         median=round(float(np.median(x)), 4), **metrics(x, kap)))
        x = np.array([D_value(subset(r, 15)[1]) for r in recs])
        trow.append(dict(config=config, index="D", scale="none", value=np.nan,
                         median=float(np.median(x)), **metrics(x, kap, fr2=True)))
        for name in ("ln_eff_strict", "ln_eff_loose"):
            x = np.array([r[name] for r in recs])
            x = np.where(np.isfinite(x), x, -1.0)
            m = metrics(x, kap)
            m["fr2"] = round(float((x[kap == 1] >= np.log(2) - 1e-9).mean()), 4)
            m["miss2"] = round(float((x[kap >= 2] < np.log(2) - 1e-9).mean()), 4)
            trow.append(dict(config=config, index=name, scale="none", value=np.nan,
                             median=round(float(np.median(np.exp(np.clip(x, None, 700)))), 2), **m))
    T = pd.DataFrame(trow)
    T.to_csv("results/index_envelope_temperature.csv", index=False)
    pd.set_option("display.width", 250)
    print(T.to_string(index=False))

    # ------------------------------------------------------------ 3. generator x K grid
    # scope "all" follows the audit convention (co-located demands in the redundant class);
    # scope "nc" drops them (co-location is known without any route).
    grow = []
    cells = [("ipsp_rho4", None, "ipsp_rho4"), ("ipsp_rho125", None, "ipsp_rho125"),
             ("yen", None, "yen"), ("yen", 0.10, "eps10"), ("yen", 0.25, "eps25")]
    for scope in ("all", "nc"):
        for base, eps, gname in cells:
            recs = [r for r in RECS if r["config"] == "multi" and r["generator"] == base
                    and (scope == "all" or r["kappa"] < 50)]
            kap = np.array([r["kappa"] for r in recs])
            for K in KS:
                subs = [subset(r, K, eps) for r in recs]
                cnt = np.array([len(c) for c, _ in subs], float)
                row = dict(scope=scope, generator=gname, K=K)
                triples = [
                    ("count", cnt),
                    ("div", np.array([div_value(J) for _, J in subs])),
                    ("D", np.array([D_value(J) for _, J in subs], float)),
                ]
                for nm, x in triples:
                    m = metrics(x, kap)
                    row["n"] = m["n"]; row["base_k1"] = m["base_k1"]
                    for k_ in ("auc", "ap_spof", "safe_cov", "spearman"):
                        row[f"{k_}_{nm}"] = m.get(k_, np.nan)
                # entropy-type aggregations: audit setting (eta=1 absolute) and best case
                for nm, col in (("expH", 0), ("rpe", 1)):
                    x = np.array([idx_values(c, J, "abs", 1.0)[col] for c, J in subs])
                    m = metrics(x, kap, fr2=True)
                    for k_ in ("auc", "ap_spof", "safe_cov", "fr2"):
                        row[f"{k_}_{nm}_eta1"] = m.get(k_, np.nan)
                    best = dict(auc=-1.0); worst = dict(auc=2.0)
                    for mode, grid in (("abs", ETAS), ("rel", THETAS)):
                        for val in grid:
                            if nm == "expH" and val == 0.0:
                                continue          # constant: equals the route count
                            x = np.array([idx_values(c, J, mode, val)[col] for c, J in subs])
                            m = metrics(x, kap, fr2=True)
                            if m.get("auc", -1) > best["auc"]:
                                best = dict(m, mode=mode, val=val)
                            if m.get("auc", 2) < worst["auc"]:
                                worst = dict(m, mode=mode, val=val)
                    row[f"auc_{nm}_best"] = best["auc"]
                    row[f"auc_{nm}_worst"] = worst["auc"]
                    row[f"safe_cov_{nm}_best"] = best.get("safe_cov", np.nan)
                    row[f"scale_{nm}_best"] = f"{best.get('mode')}:{best.get('val')}"
                grow.append(row)
    Gd = pd.DataFrame(grow)
    Gd.to_csv("results/index_envelope_grid.csv", index=False)
    print(Gd.T.to_string())

    # ------------------------------------------------------------ 4. union flow U vs D
    # Non-co-located demands only: for a co-located demand an entry node is an access
    # node and no statistic of routes is needed.
    urow = []
    ucells = [("single", "ipsp_rho4", None, "ipsp_rho4")] + [("multi", b_, e_, g_) for b_, e_, g_ in cells]
    for config, base, eps, gname in ucells:
        recs = [r for r in RECS if r["config"] == config and r["generator"] == base and r["kappa"] < 50]
        kap = np.array([r["kappa"] for r in recs])
        red = kap >= 2
        for K in KS:
            D = np.array([D_value(subset(r, K, eps)[1]) for r in recs])
            U = np.array([U_value(subset_routes(r, K, eps)) for r in recs])
            urow.append(dict(config=config, generator=gname, K=K, n=len(recs), n_redundant=int(red.sum()),
                             cov_D=round(float((D[red] >= 2).mean()), 4),
                             cov_U=round(float((U[red] >= 2).mean()), 4),
                             n_U_gt_D=int((U > D).sum()),
                             n_verdict_differs=int(((U >= 2) & (D < 2)).sum()),
                             share_D_eq_kappa=round(float((D == kap).mean()), 4),
                             share_U_eq_kappa=round(float((U == kap).mean()), 4),
                             violations_U=int((U > kap).sum()), violations_D=int((D > kap).sum())))
    Ud = pd.DataFrame(urow)
    Ud.to_csv("results/index_envelope_union.csv", index=False)
    print(Ud.to_string(index=False))

    # ------------------------------------------------------------ 5. trip length as a confounder
    # L1 = cost of the shortest route to the access set. Countable routes grow with trip
    # length, and single-street demand sits farther from access; AUCs are therefore also
    # reported within terciles of L1. Non-co-located demands.
    pub = pd.read_csv("results/index_published_perdemand.csv")
    lrow = []
    for config in ("single", "multi"):
        recs = [r for r in RECS if r["config"] == config and r["generator"] == "ipsp_rho4" and r["kappa"] < 50]
        base = pd.DataFrame(dict(city=[r["city"] for r in recs], d=[r["d"] for r in recs],
                                 kappa=[r["kappa"] for r in recs],
                                 L1=[float(r["costs"].min()) for r in recs],
                                 div=[div_value(subset(r, 15)[1]) for r in recs],
                                 D=[float(D_value(subset(r, 15)[1])) for r in recs]))
        p = pub[(pub.config == config)].drop_duplicates(["city", "d"])
        keep = [c for c in ("ln_eff_t14", "divercity") if c in p and p[c].notna().any()]
        base = base.merge(p[["city", "d"] + keep], on=["city", "d"], how="left")
        y1 = (base.kappa == 1).astype(int)
        lrow.append(dict(config=config, index="L1", stratum="all", n=len(base),
                         base_k1=round(float(y1.mean()), 4),
                         auc=round(float(roc_auc_score(1 - y1, base.L1)), 4),
                         auc_spof_by_length=round(float(roc_auc_score(y1, base.L1)), 4),
                         median_L1_k1=round(float(base.L1[y1 == 1].median()), 2),
                         median_L1_k2plus=round(float(base.L1[y1 == 0].median()), 2)))
        base["stratum"] = pd.qcut(base.L1, 3, labels=["short", "mid", "long"])
        for col in ["div", "D"] + keep:
            for st, g in [("all", base)] + [(str(k), v) for k, v in base.groupby("stratum", observed=True)]:
                g = g[g[col].notna()]
                x = np.where(np.isfinite(g[col]), g[col], -1.0)
                yy = (g.kappa >= 2).astype(int)
                lrow.append(dict(config=config, index=col, stratum=st, n=len(g),
                                 base_k1=round(float(1 - yy.mean()), 4),
                                 auc=round(float(roc_auc_score(yy, x)), 4)))
    Ld = pd.DataFrame(lrow)
    Ld.to_csv("results/index_envelope_length.csv", index=False)
    print(Ld.to_string(index=False))
    print("DONE")


if __name__ == "__main__":
    main()
