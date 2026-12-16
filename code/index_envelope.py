"""
R7 (novelty round): the diversity indices on the SAME generator x K grid as the
certificate envelope, with the logit scale left free.

Motivation. The index audit (misranking2.py / misranking_certificate.py) evaluates the
entropy-type indices under one generator (iterated penalized shortest paths, rho=4, K=15)
and one logit scale (eta=1 in raw cost units), while the disjoint-subfamily statistic D
was evaluated on a 5-generator x 3-K envelope (certificate_envelope.py). A comparison
paper must put both on the same grid, and must not let the entropy result depend on one
temperature. This script therefore stores, per demand and generator, the route costs and
the full pairwise Jaccard matrix, so that every index at every scale and every K-prefix
can be computed post hoc (index_envelope_analysis.py) without re-enumerating routes.
The routes themselves are stored too, so that the maximum flow on their union (the
tightest sound statistic of a route set) can be computed for every K-prefix.

It also computes two enumeration-free route counts in the Dial (1971) sense:
  eff_strict  number of routes to the access set whose every link moves farther from
              the entry set AND closer to the access set;
  eff_loose   number of routes to the nearest access point whose every link moves
              farther from the entry set.

Sampling replicates misranking_certificate.py and certificate_envelope.py exactly:
all demands in the four smaller cities, 250 NYC demands (seed 7); exact Yen on at most
150 labeled demands per city (seed 11).

Writes ONLY new files:
  results/index_envelope_routes.pkl
Never touches results/misranking_* or results/certificate_envelope*.
"""
import heapq
import math
import os
import pickle
import time

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

import ablations as ab
import misranking2

CITIES = ["Amsterdam, Netherlands", "Barcelona, Spain", "Paris, France",
          "Seattle, Washington, USA", "New York City, New York, USA"]
VEH = "van"; KNN = 3; EPSV = 1e-6; KMAX = 15
SAMPLE = {"New York City": 250}
YEN_CAP = 150
YEN_SEED = 11
OUT = "results/index_envelope_routes.pkl"
os.makedirs("results", exist_ok=True)


def ipsp_routes(Mv, src, access_set, K, pen):
    old = misranking2.PEN
    misranking2.PEN = pen
    try:
        return misranking2.k_routes(Mv, src, access_set, K)
    finally:
        misranking2.PEN = old


def build_yen_graph(G, access_nodes):
    H = G.copy()
    SINK = "__SINK__"
    H.add_node(SINK)
    for a in set(access_nodes):
        if a in H:
            H.add_edge(a, SINK, weight=0.0)
    return H, SINK


def yen_routes(H, SINK, ent_nodes, K):
    VS = "__VSRC__"
    for n in ent_nodes:
        H.add_edge(VS, n, weight=EPSV)
    try:
        gen = nx.shortest_simple_paths(H, VS, SINK, weight="weight")
        paths = []
        for _, p in zip(range(K), gen):
            if len(p) >= 3 and p[0] == VS and p[-1] == SINK:
                paths.append(p[1:-1])
    except nx.NetworkXNoPath:
        paths = []
    finally:
        H.remove_node(VS)
    return paths


def pack(routes, cost_fn):
    """Route costs (original weights) and the pairwise Jaccard matrix of edge sets."""
    n = len(routes)
    Es = [set(zip(p[:-1], p[1:])) for p in routes]
    costs = np.array([cost_fn(p) for p in routes], float)
    J = np.eye(n, dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            uni = len(Es[i] | Es[j])
            v = (len(Es[i] & Es[j]) / uni) if uni else 0.0
            J[i, j] = J[j, i] = v
    return costs, J


def efficient_counts(indptr, indices, r, s, entries, access_mask):
    """Dial-efficient route counts as natural logs (counts can be astronomically large).

    strict: links (i,j) with r[i] < r[j] and s[i] > s[j]; destination = access set.
    loose : links (i,j) with r[i] < r[j]; destination = nearest access point a*.
    r = cost from the entry set, s = cost to the access set.
    """
    # ---- strict
    cnt = {}
    heap = []
    for e in entries:
        if e not in cnt:
            cnt[e] = 1
            heapq.heappush(heap, (r[e], e))
    total = 0
    while heap:
        _, i = heapq.heappop(heap)
        c = cnt[i]
        if access_mask[i]:
            total += c
            continue
        ri, si = r[i], s[i]
        for jj in range(indptr[i], indptr[i + 1]):
            j = indices[jj]
            if r[j] > ri and s[j] < si:
                if j in cnt:
                    cnt[j] += c
                else:
                    cnt[j] = c
                    heapq.heappush(heap, (r[j], j))
    strict = total
    # ---- loose, to the nearest access point
    acc_idx = np.flatnonzero(access_mask)
    ra = r[acc_idx]
    if not np.isfinite(ra).any():
        return strict, 0
    astar = int(acc_idx[int(np.argmin(ra))])
    rstar = r[astar]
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
            if r[j] > ri and r[j] <= rstar:
                if j in cnt:
                    cnt[j] += c
                else:
                    cnt[j] = c
                    heapq.heappush(heap, (r[j], j))
    loose = cnt.get(astar, 0)
    return strict, loose


def lg(x):
    return float(math.log(x)) if x > 0 else float("-inf")


def main():
    t0 = time.time()
    kp = pd.read_csv("results/kappa_perdemand.csv")
    kap_single = {(r.city, int(r.d)): int(r.kappa) for r in kp[kp.orientation == "DA"].itertuples()}
    rk = pd.read_csv("results/reanchor_perdemand.csv")
    rk = rk[(rk.orientation == "DA") & (rk.k == KNN)].drop_duplicates(subset=["city", "d"])
    kap_multi = {(r.city, int(r.d)): int(r.kappa) for r in rk.itertuples()}

    RECS = []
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
        Mlil = Msub.tolil()
        lat = np.array([Gm.nodes[n]["y"] for n in nodes]); lon = np.array([Gm.nodes[n]["x"] for n in nodes])
        XY = np.column_stack([lon * np.cos(np.radians(lat.mean())) * 111320.0, lat * 110540.0])
        tree = cKDTree(XY)
        access_set = {idx[int(a)] for a in u["access"]["i_node"].tolist() if int(a) in idx}
        access_nodes = [int(a) for a in u["access"]["i_node"].tolist() if int(a) in idx]
        access_mask = np.zeros(N, bool); access_mask[list(access_set)] = True
        # cost to the access set (one reverse multi-source Dijkstra per city)
        s_pot = dijkstra(Msub.T.tocsr(), indices=sorted(access_set), min_only=True)
        indptr, indices = Msub.indptr, Msub.indices

        d_nodes = [int(n) for n in u["demand"]["i_node"].tolist() if int(n) in idx]
        cap = SAMPLE.get(short)
        if cap and len(d_nodes) > cap:
            d_nodes = sorted(np.random.RandomState(7).choice(d_nodes, cap, replace=False).tolist())
        labeled = [d for d in d_nodes if (short, d) in kap_multi]
        yen_set = set(labeled if len(labeled) <= YEN_CAP else
                      sorted(np.random.RandomState(YEN_SEED).choice(labeled, YEN_CAP,
                                                                    replace=False).tolist()))
        Hyen, SINK = build_yen_graph(G, access_nodes)
        VS = N

        def cost_idx(p):
            return float(sum(Mlil[a, b] for a, b in zip(p[:-1], p[1:])))

        def cost_lbl(p):
            return float(sum(G[a][b]["weight"] for a, b in zip(p[:-1], p[1:])))

        done = 0
        for d in d_nodes:
            # ---------------- single-entry configuration (paper baseline generator only)
            if (short, d) in kap_single:
                routes = ipsp_routes(Msub, idx[d], access_set, KMAX, 4.0)
                if routes:
                    costs, J = pack(routes, cost_idx)
                    r_pot = dijkstra(Msub, indices=idx[d])
                    es, el = efficient_counts(indptr, indices, r_pot, s_pot, [idx[d]], access_mask)
                    RECS.append(dict(config="single", generator="ipsp_rho4", city=short, d=d,
                                     kappa=kap_single[(short, d)], costs=costs, J=J,
                                     routes=[tuple(p) for p in routes],
                                     ln_eff_strict=lg(es), ln_eff_loose=lg(el)))
            # ---------------- multi-entry configuration (full generator grid)
            if (short, d) in kap_multi:
                kappa = kap_multi[(short, d)]
                _, nn = tree.query(XY[idx[d]], k=KNN)
                ent = sorted(set([idx[d]] + [int(x) for x in np.atleast_1d(nn)]))
                ent_nodes = [nodes[i] for i in ent]
                rows_ = np.concatenate([mr, np.full(len(ent), VS, np.int64)])
                cols_ = np.concatenate([mc, np.array(ent, np.int64)])
                vals_ = np.concatenate([md, np.full(len(ent), EPSV, float)])
                Mv = csr_matrix((vals_, (rows_, cols_)), shape=(N + 1, N + 1))
                r_pot = dijkstra(Mv, indices=VS)[:N]
                es, el = efficient_counts(indptr, indices, r_pot, s_pot, ent, access_mask)
                for pen, gname in ((4.0, "ipsp_rho4"), (1.25, "ipsp_rho125")):
                    routes = [p[1:] for p in ipsp_routes(Mv, VS, access_set, KMAX, pen)
                              if len(p) > 1 and p[0] == VS]
                    if routes:
                        costs, J = pack(routes, cost_idx)
                        RECS.append(dict(config="multi", generator=gname, city=short, d=d,
                                         kappa=kappa, costs=costs, J=J,
                                         routes=[tuple(p) for p in routes],
                                         ln_eff_strict=lg(es), ln_eff_loose=lg(el)))
                if d in yen_set:
                    yfull = yen_routes(Hyen, SINK, ent_nodes, KMAX)
                    if yfull:
                        costs, J = pack(yfull, cost_lbl)
                        RECS.append(dict(config="multi", generator="yen", city=short, d=d,
                                         kappa=kappa, costs=costs, J=J,
                                         routes=[tuple(p) for p in yfull],
                                         ln_eff_strict=lg(es), ln_eff_loose=lg(el)))
            done += 1
            if done % 100 == 0:
                print(f"  {done} demands ({time.time()-t1:.0f}s)", flush=True)
        print(f"  city done: {done} demands ({time.time()-t1:.0f}s)", flush=True)
        with open(OUT, "wb") as f:
            pickle.dump(RECS, f, protocol=pickle.HIGHEST_PROTOCOL)

    with open(OUT, "wb") as f:
        pickle.dump(RECS, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"records: {len(RECS)}", flush=True)
    print(f"DONE ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
