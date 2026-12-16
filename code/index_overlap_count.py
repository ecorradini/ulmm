#!/usr/bin/env python3
"""Overlap-penalised route count of Chan, Chen, Li, Xu and Lam (2021, J. Transp. Geogr. 91,
102945, Eqs. 1-4) against the exact access redundancy kappa.

Definition audited (their Section 4.2):
  reasonable routes   routes on which every link a=(u,v) satisfies
                      (1 + tau) (c_m(v) - c_m(u)) >= c_a, with c_m the least cost from the
                      origin and tau = 1.5 (their value); a link with c_m(v) <= c_m(u) fails;
  route diversity     D_mn = R_mn - sum_{k != h} SC_kh,  SC_kh = c_kh / sqrt(c_k c_h),
                      c_kh the cost of the links common to routes k and h.
The sum over k != h is read over unordered pairs (column chan_unordered); the reading over
ordered pairs (each pair twice) is kept as chan_ordered. Both are reported.

Adaptation, as for the effective-route count in index_published.py: the origin is the entry
set of the demand and the destination its nearest access node. Sampling is identical to
index_published.py (all demands in four cities, 250 New York City zones, seed 7).

Writes results/index_overlap_perdemand.csv and results/index_overlap_summary.csv.
Run from experiments/.
"""
import math
import time

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

import ablations as ab
from index_published import CITIES, EPSV, KCAP, KNN, SAMPLE, VEH, metrics

TAU = 1.5
RMAX = 5000  # safety cap on enumerated routes; never reached on the audited sample


def reasonable_routes(indptr, indices, data, r, entries, astar):
    """All reasonable routes entry set -> astar as lists of (u, v, cost). None if > RMAX."""
    rstar = r[astar]
    # backward pruning: nodes from which astar is reachable inside the reasonable subnetwork
    ok_edge = {}

    def out_edges(i):
        if i not in ok_edge:
            ri = r[i]
            lst = []
            for jj in range(indptr[i], indptr[i + 1]):
                j = indices[jj]
                rj = r[j]
                if rj > ri and rj <= rstar and data[jj] <= (1.0 + TAU) * (rj - ri) + 1e-12:
                    lst.append((int(j), float(data[jj])))
            ok_edge[i] = lst
        return ok_edge[i]

    reach = {astar: True}

    def can_reach(i):
        # iterative DFS with memo
        stack = [i]
        while stack:
            v = stack[-1]
            if v in reach:
                stack.pop()
                continue
            pend = [j for j, _ in out_edges(v) if j not in reach]
            if pend:
                stack.extend(pend)
            else:
                reach[v] = any(reach[j] for j, _ in out_edges(v))
                stack.pop()
        return reach[i]

    routes = []
    for e in sorted(set(entries)):
        if not can_reach(e):
            continue
        stack = [(e, [])]
        while stack:
            v, path = stack.pop()
            if v == astar:
                routes.append(path)
                if len(routes) > RMAX:
                    return None
                continue
            for j, c in out_edges(v):
                if reach.get(j) or can_reach(j):
                    stack.append((j, path + [(v, j, c)]))
    return routes


def chan_diversity(routes):
    R = len(routes)
    if R <= 1:
        return float(R), float(R)
    eid = {}
    rows, cols, w = [], [], []
    for k, p in enumerate(routes):
        for (u, v, c) in p:
            key = (u, v)
            if key not in eid:
                eid[key] = len(eid)
                w.append(c)
            rows.append(k)
            cols.append(eid[key])
    M = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(R, len(eid)))
    w = np.array(w)
    C = (M.multiply(w)) @ M.T  # C[k,h] = cost of common links
    C = np.asarray(C.todense())
    ck = np.diag(C).copy()
    denom = np.sqrt(np.outer(ck, ck))
    SC = np.divide(C, denom, out=np.zeros_like(C), where=denom > 0)
    off = SC.sum() - np.trace(SC)  # ordered pairs k != h
    return R - off / 2.0, R - off


def main():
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
                    rec.update(n_reasonable=1, chan_unordered=1.0, chan_ordered=1.0)
                else:
                    routes = reasonable_routes(indptr, indices, data, r, ent, astar)
                    if routes is None:
                        rec.update(n_reasonable=np.nan, chan_unordered=np.nan, chan_ordered=np.nan)
                    else:
                        du, do = chan_diversity(routes)
                        rec.update(n_reasonable=len(routes), chan_unordered=du, chan_ordered=do)
                rows.append(rec)
        print(f"[{short}] done ({time.time()-t1:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv("results/index_overlap_perdemand.csv", index=False)

    # consistency with the count of index_published.py (same definition at tau = 1.5)
    pub = pd.read_csv("results/index_published_perdemand.csv")
    m = df.merge(pub[["config", "city", "d", "ln_eff_t15"]].drop_duplicates(["config", "city", "d"]),
                 on=["config", "city", "d"], how="left")
    exp_cnt = np.exp(m.ln_eff_t15.where(np.isfinite(m.ln_eff_t15), np.nan))
    both = m.n_reasonable.notna() & exp_cnt.notna()
    mismatch = int((np.abs(m.n_reasonable[both] - exp_cnt[both]) > 0.5).sum())
    summ = []
    for config in ("single", "multi"):
        sub = df[df.config == config]
        for scope, s in (("all", sub), ("non_colocated", sub[sub.kappa < KCAP])):
            for col in ("n_reasonable", "chan_unordered", "chan_ordered"):
                t = s[s[col].notna()]
                x = t[col].to_numpy(float)
                mm = metrics(x, t.kappa.to_numpy())
                k1 = t.kappa.to_numpy() == 1
                mm["share_k1_ge2"] = round(float((x[k1] >= 2 - 1e-9).mean()), 4)
                mm["n_capped"] = int(s[col].isna().sum())
                summ.append(dict(config=config, scope=scope, index=col, **mm))
    S = pd.DataFrame(summ)
    S["count_mismatch_vs_published_script"] = mismatch
    S["rows_compared"] = int(both.sum())
    S.to_csv("results/index_overlap_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(S.to_string(index=False), flush=True)
    print(f"DONE ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
