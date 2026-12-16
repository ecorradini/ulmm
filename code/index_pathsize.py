#!/usr/bin/env python3
"""Path-size route diversity of Li, Teng and Wang (2024, Transp. Policy 146, 42-58, Eq. 10)
against the exact access redundancy kappa.

Definition audited (their Section 3.2.1):
  route diversity   D_mn = sum_k l_k / (l_k + sum_{j in k} sum_{k' != k} delta_{j,k'} d_j),
                    l_k the cost of route k, d_j the cost of segment j, delta_{j,k'} = 1 if
                    route k' uses segment j: each route counts as its cost over its cost
                    plus the cost of its segments repeated in the other routes.

Adaptation. Li et al. build the route set by depth-first search of all paths whose cost is
at most psi + 2 sqrt(psi), psi the shortest cost, on a multilayer transit network with a
cap on transfers. The buffer depends on the unit of cost and the set of all paths within
it is not enumerable on a street network, so the index is computed here on the reasonable
routes of index_overlap_count.py (Dial-efficient, length test tau = 1.5), the route set of
the overlap-penalised count. Origin, destination and sampling are as in that script.

Writes results/index_pathsize_perdemand.csv and results/index_pathsize_summary.csv.
Run from experiments/.
"""
import time

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

import ablations as ab
from index_overlap_count import reasonable_routes
from index_published import CITIES, EPSV, KCAP, KNN, SAMPLE, VEH, metrics


def li_path_size(routes):
    """Eq. (10) of Li et al. (2024) on a list of routes given as lists of (u, v, cost)."""
    R = len(routes)
    if R <= 1:
        return float(R)
    use = {}
    for p in routes:
        for (u, v, c) in p:
            use[(u, v)] = use.get((u, v), 0) + 1
    tot = 0.0
    for p in routes:
        lk = sum(c for (_, _, c) in p)
        rep = sum(c * (use[(u, v)] - 1) for (u, v, c) in p)
        tot += lk / (lk + rep)
    return tot


def _selftest():
    # K routes sharing one edge, ell further edges each, unit costs: K (ell+1) / (ell+K)
    for K, ell in ((2, 1), (5, 3), (40, 7)):
        routes = [[("s", "m", 1.0)] + [((k, i), (k, i + 1), 1.0) for i in range(ell)] for k in range(K)]
        assert abs(li_path_size(routes) - K * (ell + 1) / (ell + K)) < 1e-12
    # disjoint routes count one each; identical routes count one in total
    assert abs(li_path_size([[("a", "b", 2.0)], [("a", "c", 3.0)]]) - 2.0) < 1e-12
    assert abs(li_path_size([[("a", "b", 2.0)], [("a", "b", 2.0)], [("a", "b", 2.0)]]) - 1.0) < 1e-12


def main():
    _selftest()
    t0 = time.time()
    kp = pd.read_csv("results/kappa_perdemand.csv")
    kap_single = {(r.city, int(r.d)): int(r.kappa) for r in kp[kp.orientation == "DA"].itertuples()}
    rk = pd.read_csv("results/reanchor_perdemand.csv")
    rk = rk[(rk.orientation == "DA") & (rk.k == KNN)].drop_duplicates(subset=["city", "d"])
    kap_multi = {(r.city, int(r.d)): int(r.kappa) for r in rk.itertuples()}
    rows = []
    for c in CITIES:
        short = c.split(",")[0]
        t1 = time.time()
        u = ab.load_ulmm(c)
        Gm = u["graph"]
        G, _, _ = ab.collapsed_graph(u, VEH)
        nodes = list(G.nodes()); idx = {n: i for i, n in enumerate(nodes)}; N = len(nodes)
        mr = np.array([idx[a] for a, b in G.edges()], np.int64)
        mc = np.array([idx[b] for a, b in G.edges()], np.int64)
        md = np.array([float(G[a][b]["weight"]) for a, b in G.edges()], float)
        Msub = csr_matrix((md, (mr, mc)), shape=(N, N))
        indptr, indices, data = Msub.indptr, Msub.indices, Msub.data
        lat = np.array([Gm.nodes[n]["y"] for n in nodes]); lon = np.array([Gm.nodes[n]["x"] for n in nodes])
        XY = np.column_stack([lon * np.cos(np.radians(lat.mean())) * 111320.0, lat * 110540.0])
        tree = cKDTree(XY)
        access_idx = np.array(sorted({idx[int(a)] for a in u["access"]["i_node"].tolist()
                                      if int(a) in idx}), np.int64)
        d_nodes = [int(n) for n in u["demand"]["i_node"].tolist() if int(n) in idx]
        cap = SAMPLE.get(short)
        if cap and len(d_nodes) > cap:
            d_nodes = sorted(np.random.RandomState(7).choice(d_nodes, cap, replace=False).tolist())
        VS = N
        for d in d_nodes:
            for config in ("single", "multi"):
                kap = (kap_single if config == "single" else kap_multi).get((short, d))
                if kap is None:
                    continue
                if config == "single":
                    ent = [idx[d]]
                    r = dijkstra(Msub, indices=idx[d])
                else:
                    _, nn = tree.query(XY[idx[d]], k=KNN)
                    ent = sorted(set([idx[d]] + [int(x) for x in np.atleast_1d(nn)]))
                    rows_ = np.concatenate([mr, np.full(len(ent), VS, np.int64)])
                    cols_ = np.concatenate([mc, np.array(ent, np.int64)])
                    vals_ = np.concatenate([md, np.full(len(ent), EPSV, float)])
                    Mv = csr_matrix((vals_, (rows_, cols_)), shape=(N + 1, N + 1))
                    r = dijkstra(Mv, indices=VS)[:N]
                ra = r[access_idx]
                if not np.isfinite(ra).any():
                    continue
                astar = int(access_idx[int(np.argmin(ra))])
                rec = dict(config=config, city=short, d=d, kappa=kap)
                if astar in ent:
                    rec.update(n_reasonable=1, li_path_size=1.0)
                else:
                    routes = reasonable_routes(indptr, indices, data, r, ent, astar)
                    if routes is None:
                        rec.update(n_reasonable=np.nan, li_path_size=np.nan)
                    else:
                        rec.update(n_reasonable=len(routes), li_path_size=li_path_size(routes))
                rows.append(rec)
        print(f"[{short}] done ({time.time()-t1:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv("results/index_pathsize_perdemand.csv", index=False)

    # the route sets must be those of index_overlap_count.py
    ov = pd.read_csv("results/index_overlap_perdemand.csv")
    key = ["config", "city", "d"]
    m = df.drop_duplicates(key).merge(ov[key + ["n_reasonable"]].drop_duplicates(key), on=key,
                                      how="left", suffixes=("", "_ov"))
    mismatch = int((m.n_reasonable != m.n_reasonable_ov).sum())
    summ = []
    for config in ("single", "multi"):
        sub = df[df.config == config]
        for scope, s in (("all", sub), ("non_colocated", sub[sub.kappa < KCAP])):
            t = s[s.li_path_size.notna()]
            x = t.li_path_size.to_numpy(float)
            mm = metrics(x, t.kappa.to_numpy())
            k1 = t.kappa.to_numpy() == 1
            mm["share_k1_ge2"] = round(float((x[k1] >= 2 - 1e-9).mean()), 4)
            mm["share_k1_gt1"] = round(float((x[k1] > 1 + 1e-9).mean()), 4)
            mm["max_k1"] = round(float(x[k1].max()), 4)
            mm["le_count"] = int((x <= t.n_reasonable.to_numpy(float) + 1e-9).all())
            mm["n_capped"] = int(s.li_path_size.isna().sum())
            summ.append(dict(config=config, scope=scope, index="li_path_size", **mm))
    S = pd.DataFrame(summ)
    S["count_mismatch_vs_overlap_script"] = mismatch
    S["rows_compared"] = len(m)
    S.to_csv("results/index_pathsize_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(S.to_string(index=False), flush=True)
    print(f"DONE ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
