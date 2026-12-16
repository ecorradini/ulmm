"""
R7b (novelty round): the route-redundancy indices as PUBLISHED, against exact kappa.

The index audit so far used four indices on K generated routes. Two of them (the logit
entropy effective number and its similarity-corrected version) have no published use as
a redundancy measure. This script adds the indices the transport literature does use:

  eff_tXX   number of EFFECTIVE routes to the nearest access point, as in Xu, Chen,
            Jansuwan, Yang, Ryu (2018, TR-B 114): a route is counted if every link (a) moves
            farther from the origin, l(head) > l(tail) [Dial's efficient route, origin
            form], and (b) is not too long, c_a <= (1+tau) * (l(head) - l(tail)) [their
            Eq. 2]. tau = 1.4 is their urban case study, 1.5 the metro studies
            (Jing et al. 2019; Chan et al. 2021). eff_none drops (b) (Yang et al. 2017).
            Counted without enumeration by a forward pass over the acyclic sub-network
            (Meng, Lee, Cheu 2005), so there is no route budget K.
  n_short   number of shortest paths to the nearest access point (Deng & Wu 2024).
  divercity (1 - mean length-weighted Jaccard) x |NSR|, NSR = routes within 30% of the
            fastest among k = 10 routes from path penalization with p = 0.1 (Cornacchia et
            al., arXiv:2510.02582). Multi-entry configuration only.

Sampling replicates misranking_certificate.py (all demands in four cities, 250 NYC, seed 7).

Outputs (new files only):
  results/index_published_perdemand.csv
  results/index_published_summary.csv
"""
import heapq
import math
import os
import time

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

import ablations as ab

CITIES = ["Amsterdam, Netherlands", "Barcelona, Spain", "Paris, France",
          "Seattle, Washington, USA", "New York City, New York, USA"]
VEH = "van"; KNN = 3; EPSV = 1e-6; KCAP = 50
SAMPLE = {"New York City": 250}
TAUS = {"none": None, "t14": 1.4, "t15": 1.5}
DC_K = 10; DC_P = 0.1; DC_EPS = 0.30
os.makedirs("results", exist_ok=True)


def effective_counts(indptr, indices, data, r, entries, astar):
    """ln(number of effective routes entry set -> astar) for each tau, and the number of
    shortest paths. One forward pass per variant over nodes in increasing r."""
    out = {}
    rstar = r[astar]
    for name, tau in TAUS.items():
        cnt = {}
        heap = []
        for e in entries:
            if e not in cnt:
                cnt[e] = 1
                heapq.heappush(heap, (r[e], e))
        while heap:
            _, i = heapq.heappop(heap)
            if i == astar:
                continue
            c = cnt[i]
            ri = r[i]
            for jj in range(indptr[i], indptr[i + 1]):
                j = indices[jj]
                rj = r[j]
                if rj > ri and rj <= rstar:
                    if tau is not None and data[jj] > (1.0 + tau) * (rj - ri) + 1e-12:
                        continue
                    if j in cnt:
                        cnt[j] += c
                    else:
                        cnt[j] = c
                        heapq.heappush(heap, (rj, j))
        v = cnt.get(astar, 0)
        out[f"ln_eff_{name}"] = float(math.log(v)) if v > 0 else float("-inf")
    # number of shortest paths: tight links only
    cnt = {}
    heap = []
    for e in entries:
        if e not in cnt:
            cnt[e] = 1
            heapq.heappush(heap, (r[e], e))
    while heap:
        _, i = heapq.heappop(heap)
        if i == astar:
            continue
        c = cnt[i]
        ri = r[i]
        for jj in range(indptr[i], indptr[i + 1]):
            j = indices[jj]
            rj = r[j]
            if rj > ri and rj <= rstar and abs(ri + data[jj] - rj) <= 1e-9 * max(1.0, rj):
                if j in cnt:
                    cnt[j] += c
                else:
                    cnt[j] = c
                    heapq.heappush(heap, (rj, j))
    out["n_short"] = float(cnt.get(astar, 0))
    return out


def penalized_routes(M, src, access_idx, K, p):
    """Path penalization as in DiverCity: after each route, multiply its edge weights by
    (1 + p). No additive term. Returns node-index routes."""
    data = M.data.copy(); indptr = M.indptr; indices = M.indices
    N = M.shape[0]
    routes = []
    for _ in range(K):
        Mw = csr_matrix((data, indices, indptr), shape=(N, N))
        dist, pred = dijkstra(Mw, indices=src, return_predecessors=True)
        da = dist[access_idx]
        if not np.isfinite(da).any():
            break
        best = int(access_idx[np.argmin(da)])
        path = []; v = best
        while v != src and v >= 0:
            path.append(v); v = pred[v]
        if v != src:
            break
        path.append(src); path.reverse()
        routes.append(path)
        for a_, b_ in zip(path[:-1], path[1:]):
            for jj in range(indptr[a_], indptr[a_ + 1]):
                if indices[jj] == b_:
                    data[jj] *= (1.0 + p); break
    return routes


def divercity(routes, W):
    """(1 - mean weighted Jaccard) * |NSR| on substrate edges with original weights W."""
    uniq = []
    seen = set()
    for p in routes:
        t = tuple(p)
        if t not in seen:
            seen.add(t); uniq.append(p)
    es = [{(a, b): W[(a, b)] for a, b in zip(p[:-1], p[1:])} for p in uniq]
    cost = [sum(e.values()) for e in es]
    if not cost:
        return np.nan, 0, np.nan
    base = min(cost)
    keep = [e for e, c in zip(es, cost) if c <= (1 + DC_EPS) * base + 1e-12]
    n = len(keep)
    if n < 2:
        return 0.0, n, 0.0
    js = []
    for i in range(n):
        for j in range(i + 1, n):
            inter = sum(w for k, w in keep[i].items() if k in keep[j])
            union = sum(keep[i].values()) + sum(keep[j].values()) - inter
            js.append(inter / union if union > 0 else 1.0)
    spread = 1.0 - float(np.mean(js))
    return spread * n, n, spread


def metrics(x, kappa):
    x = np.asarray(x, float); kappa = np.asarray(kappa)
    y2 = (kappa >= 2).astype(int); y1 = (kappa == 1).astype(int)
    out = dict(n=len(x), base_k1=round(float(y1.mean()), 4))
    if len(np.unique(y2)) < 2 or len(x) == 0:
        return out
    out["auc"] = round(float(roc_auc_score(y2, x)), 4)
    out["ap_spof"] = round(float(average_precision_score(y1, -x)), 4)
    mx = x[y1 == 1].max()
    out["safe_cov"] = round(float((x[y2 == 1] > mx + 1e-12).mean()), 4)
    out["spearman"] = round(float(spearmanr(x, kappa).correlation), 4)
    out["median_k1"] = round(float(np.median(x[y1 == 1])), 4)
    out["median_k2plus"] = round(float(np.median(x[y2 == 1])), 4)
    return out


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
        print(f"[{c}]", flush=True)
        t1 = time.time()
        u = ab.load_ulmm(c)
        Gm = u["graph"]
        G, _, _ = ab.collapsed_graph(u, VEH)
        nodes = list(G.nodes()); idx = {n: i for i, n in enumerate(nodes)}; N = len(nodes)
        mr = np.array([idx[a] for a, b in G.edges()], np.int64)
        mc = np.array([idx[b] for a, b in G.edges()], np.int64)
        md = np.array([float(G[a][b]["weight"]) for a, b in G.edges()], float)
        Msub = csr_matrix((md, (mr, mc)), shape=(N, N))
        W = {(int(a), int(b)): float(w) for a, b, w in zip(mr, mc, md)}
        indptr, indices, data = Msub.indptr, Msub.indices, Msub.data
        lat = np.array([Gm.nodes[n]["y"] for n in nodes]); lon = np.array([Gm.nodes[n]["x"] for n in nodes])
        XY = np.column_stack([lon * np.cos(np.radians(lat.mean())) * 111320.0, lat * 110540.0])
        tree = cKDTree(XY)
        access_idx = np.array(sorted({idx[int(a)] for a in u["access"]["i_node"].tolist()
                                      if int(a) in idx}), np.int64)
        access_set = set(access_idx.tolist())
        d_nodes = [int(n) for n in u["demand"]["i_node"].tolist() if int(n) in idx]
        cap = SAMPLE.get(short)
        if cap and len(d_nodes) > cap:
            d_nodes = sorted(np.random.RandomState(7).choice(d_nodes, cap, replace=False).tolist())
        VS = N
        done = 0
        for d in d_nodes:
            if (short, d) in kap_single:
                r = dijkstra(Msub, indices=idx[d])
                ra = r[access_idx]
                if np.isfinite(ra).any():
                    astar = int(access_idx[int(np.argmin(ra))])
                    rec = dict(config="single", city=short, d=d, kappa=kap_single[(short, d)])
                    if astar == idx[d]:
                        rec.update({f"ln_eff_{k}": 0.0 for k in TAUS}, n_short=1.0)
                    else:
                        rec.update(effective_counts(indptr, indices, data, r, [idx[d]], astar))
                    rows.append(rec)
            if (short, d) in kap_multi:
                _, nn = tree.query(XY[idx[d]], k=KNN)
                ent = sorted(set([idx[d]] + [int(x) for x in np.atleast_1d(nn)]))
                rows_ = np.concatenate([mr, np.full(len(ent), VS, np.int64)])
                cols_ = np.concatenate([mc, np.array(ent, np.int64)])
                vals_ = np.concatenate([md, np.full(len(ent), EPSV, float)])
                Mv = csr_matrix((vals_, (rows_, cols_)), shape=(N + 1, N + 1))
                r = dijkstra(Mv, indices=VS)[:N]
                ra = r[access_idx]
                if np.isfinite(ra).any():
                    astar = int(access_idx[int(np.argmin(ra))])
                    rec = dict(config="multi", city=short, d=d, kappa=kap_multi[(short, d)])
                    if astar in ent:
                        rec.update({f"ln_eff_{k}": 0.0 for k in TAUS}, n_short=1.0)
                    else:
                        rec.update(effective_counts(indptr, indices, data, r, ent, astar))
                    routes = [p[1:] for p in penalized_routes(Mv, VS, access_idx, DC_K, DC_P)
                              if len(p) > 1 and p[0] == VS]
                    dc, nsr, spread = divercity(routes, W)
                    rec.update(divercity=dc, dc_nsr=nsr, dc_spread=spread)
                    rows.append(rec)
            done += 1
            if done % 100 == 0:
                print(f"  {done} demands ({time.time()-t1:.0f}s)", flush=True)
        print(f"  city done: {done} demands ({time.time()-t1:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv("results/index_published_perdemand.csv", index=False)

    df = pd.DataFrame(rows)
    df.to_csv("results/index_published_perdemand.csv", index=False)
    summ = []
    for config in ("single", "multi"):
        sub = df[df.config == config]
        for scope, s in (("all", sub), ("non_colocated", sub[sub.kappa < KCAP])):
            for col in ["ln_eff_none", "ln_eff_t14", "ln_eff_t15", "n_short",
                        "divercity", "dc_nsr", "dc_spread"]:
                if col not in s or s[col].notna().sum() == 0:
                    continue
                t = s[s[col].notna()]
                x = t[col].to_numpy(float)
                x = np.where(np.isfinite(x), x, -1.0)
                m = metrics(x, t.kappa.to_numpy())
                if col.startswith("ln_eff"):
                    k1 = t.kappa.to_numpy() == 1
                    m["share_k1_ge2"] = round(float((x[k1] >= math.log(2) - 1e-9).mean()), 4)
                    m["share_k1_ge10"] = round(float((x[k1] >= math.log(10) - 1e-9).mean()), 4)
                    m["median_count_k1"] = round(float(np.exp(np.median(x[k1]))), 2)
                    m["median_count_k2plus"] = round(float(np.exp(np.median(x[~k1]))), 2)
                summ.append(dict(config=config, scope=scope, index=col, **m))
    S = pd.DataFrame(summ)
    S.to_csv("results/index_published_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(S.to_string(index=False), flush=True)
    print(f"DONE ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
