#!/usr/bin/env python3
"""E-AUDIT: verify every load-bearing hand-transcribed number in the manuscript
against the results CSVs it was transcribed from.

Usage:  python3 audit_numbers.py            # audit the numbers of the current paper
Exit code 0 iff no FAIL lines.

Each check compares a value recomputed from results/*.csv with the value printed
in the manuscript (hard-coded here, table cell by table cell). Rounding rule:
match after rounding to the manuscript's printed precision.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
# Layout-agnostic root: in the working tree the scripts sit beside results/;
# in the released repository they live in code/ with results/ one level up.
if not (HERE / "results").exists() and (HERE.parent / "results").exists():
    HERE = HERE.parent
R = HERE / "results"
KCAP = 50  # reanchor_kappa.py display cap; kappa==KCAP means co-located (entry ∩ access ≠ ∅)

checks = []  # (status, label, computed, expected)


def check(label, computed, expected, nd=2):
    """Match raw computed value against the printed one within print precision.
    Tolerance 0.5*10^-nd covers both round-half-up and round-half-even printings."""
    if computed is None or (isinstance(computed, float) and np.isnan(computed)):
        checks.append(("FAIL", label, "nan", expected))
        return
    got = float(computed)
    ok = abs(got - float(expected)) <= 0.5 * 10 ** (-nd) + 1e-9
    checks.append(("PASS" if ok else "FAIL", label, round(got, nd + 2), expected))


def info(label, value):
    checks.append(("INFO", label, value, ""))


# ---------------------------------------------------------------- load
per = pd.read_csv(R / "reanchor_summary.csv")
pdm = pd.read_csv(R / "reanchor_perdemand.csv")
ksw = pd.read_csv(R / "ksweep_summary.csv")
mis = pd.read_csv(R / "misranking_multientry_summary.csv")
ext = pd.read_csv(R / "external_spof.csv")
hc = pd.read_csv(R / "kappa_healthcare_summary.csv")
pop = pd.read_csv(R / "kappa_popweight_summary.csv")
nod = pd.read_csv(R / "kappa_nodedisjoint_summary.csv")
phy = pd.read_csv(R / "kappa_physical_summary.csv")
ksens = pd.read_csv(R / "k_sensitivity.csv")

CITIES = ["Amsterdam", "Barcelona", "Paris", "Seattle", "New York City"]
# CSV city label for NYC
NYC = [c for c in pdm.city.unique() if "York" in c][0]
cname = {c: (NYC if c == "New York City" else c) for c in CITIES}


def pool_share(df, kval):
    """Demand-weighted pooled share of kappa==kval. Weights are RAW city demand
    masses (New York City carries ~44% of the pooled mass), so concatenating
    rows pools cities by demand mass, the manuscript's declared convention."""
    if kval == ">=2":
        m = df.kappa >= 2
    else:
        m = df.kappa == kval
    return df.w[m].sum() / df.w.sum()


def pool_share_n(df, kval):
    """Pooled share weighting each city by its zone count n."""
    tot = 0.0
    wtot = 0.0
    for c, g in df.groupby("city"):
        if kval == ">=2":
            m = g.kappa >= 2
        else:
            m = g.kappa == kval
        s = g.w[m].sum() / g.w.sum()
        tot += s * len(g)
        wtot += len(g)
    return tot / wtot


# ============================================================ Table 5 (tab:kappa)
# per-city w0/w1/w2 at k=3, both orientations; med kappa; pooled w1 AD .08 DA .07
T5 = {  # city: (AD w0,w1,w2, DA w0,w1,w2, med)
    "Amsterdam": (0.00, 0.12, 0.88, 0.00, 0.13, 0.87, 3),
    "Barcelona": (0.00, 0.12, 0.88, 0.00, 0.11, 0.89, 3),
    "Paris": (0.00, 0.12, 0.88, 0.01, 0.10, 0.89, 3),
    "Seattle": (0.00, 0.07, 0.93, 0.00, 0.06, 0.94, 3),
    "New York City": (0.00, 0.04, 0.96, 0.00, 0.04, 0.96, 4),
}
for city, exp in T5.items():
    for oi, orient in enumerate(("AD", "DA")):
        row = per[(per.city == cname[city]) & (per.orientation == orient) & (per.k == 3)]
        if row.empty:
            check(f"T5 {city} {orient}", None, exp[oi * 3])
            continue
        row = row.iloc[0]
        check(f"T5 {city} {orient} w0", row.w0, exp[oi * 3 + 0])
        check(f"T5 {city} {orient} w1", row.w1, exp[oi * 3 + 1])
        check(f"T5 {city} {orient} w2", row.w2, exp[oi * 3 + 2])
    g = pdm[(pdm.city == cname[city]) & (pdm.orientation == "DA") & (pdm.k == 3)]
    # paper's median includes co-located zones (kappa capped at KCAP = treated as +inf);
    # the median is robust to them, matching the kappa=infinity reporting convention
    check(f"T5 {city} med kappa (DA, incl. co-located)", np.median(g.kappa), exp[6], nd=0)

# Pooling convention: demand-mass (raw weights concatenated; NYC ~44% of mass),
# as declared in Sec. V-A. Equal-city pooling (mean of per-city shares) is the
# ~9% alternative quoted there.
for orient, expw1 in (("AD", 0.08), ("DA", 0.07)):
    g = pdm[(pdm.orientation == orient) & (pdm.k == 3)]
    check(f"T5 pooled w1 {orient} [demand-mass pooling]", pool_share(g, 1), expw1)
    ec = g.groupby("city").apply(lambda x: x.w[x.kappa == 1].sum() / x.w.sum(),
                                 include_groups=False).mean()
    checks.append(("INFO", f"T5 pooled w1 {orient} equal-city alternative",
                   round(float(ec), 3), "paper quotes ~9% (DA)"))

# ============================================================ Table 7 (tab:anchoring)
# DA orientation. single-entry k=1: kappa1, kappa0, cut-adj ; multi k=3 same.
T7 = {
    "Amsterdam": (0.40, 0.02, 0.94, 0.13, 0.00, 0.77),
    "Barcelona": (0.43, 0.01, 0.99, 0.11, 0.00, 0.59),
    "Paris": (0.40, 0.01, 0.95, 0.10, 0.01, 0.88),
    "Seattle": (0.34, 0.01, 0.98, 0.06, 0.00, 0.93),
    "New York City": (0.22, 0.00, 0.97, 0.04, 0.00, 0.79),
}
for city, exp in T7.items():
    for ki, k in enumerate((1, 3)):
        row = per[(per.city == cname[city]) & (per.orientation == "DA") & (per.k == k)]
        if row.empty:
            continue
        row = row.iloc[0]
        check(f"T7 {city} k{k} w1", row.w1, exp[ki * 3 + 0])
        check(f"T7 {city} k{k} w0", row.w0, exp[ki * 3 + 1])
        if not pd.isna(row.cut_first_share):
            check(f"T7 {city} k{k} cut-adj", row.cut_first_share, exp[ki * 3 + 2])
g1 = pdm[(pdm.orientation == "DA") & (pdm.k == 1)]
g3 = pdm[(pdm.orientation == "DA") & (pdm.k == 3)]
check("T7 pooled k1 w1", pool_share(g1, 1), 0.31)
check("T7 pooled k3 w1", pool_share(g3, 1), 0.07)
# pooled cut-adj: share of kappa==1 demands (weighted) with cut_first==1
for k, exp in ((1, 0.97), (3, 0.79)):
    g = pdm[(pdm.orientation == "DA") & (pdm.k == k) & (pdm.kappa == 1)]
    check(f"T7 pooled k{k} cut-adj", (g.w * (g.cut_first == 1)).sum() / g.w.sum(), exp)

# ============================================================ Table 8 (tab:ksweep)
T8 = {
    "Amsterdam": (0.40, 0.22, 0.12, 0.06, 0.05, 0.02),
    "Barcelona": (0.43, 0.24, 0.11, 0.05, 0.02, 0.00),
    "Paris": (0.40, 0.20, 0.10, 0.08, 0.07, 0.00),
    "Seattle": (0.34, 0.10, 0.06, 0.03, 0.01, 0.00),
    "New York City": (0.22, 0.10, 0.04, 0.03, 0.01, 0.00),
}
LBL = ["1", "2", "3", "4", "5", "r250"]
ksw["k_label"] = ksw.k_label.astype(str)
for city, exp in T8.items():
    for j, lbl in enumerate(LBL):
        row = ksw[(ksw.city == cname[city]) & (ksw.k_label == lbl)]
        if row.empty:
            check(f"T8 {city} k={lbl}", None, exp[j])
            continue
        check(f"T8 {city} k={lbl} w1", row.iloc[0].w1, exp[j])
POOLED8 = (0.31, 0.15, 0.07, 0.04, 0.03, 0.003)
kswp = pd.read_csv(R / "ksweep_perdemand.csv")
kswp["k_label"] = kswp.k_label.astype(str)
for j, lbl in enumerate(LBL):
    sub = kswp[kswp.k_label == lbl]
    if sub.empty:
        checks.append(("INFO", f"T8 pooled k={lbl}", "no perdemand rows", POOLED8[j]))
        continue
    val = sub.w[sub.kappa == 1].sum() / sub.w.sum()
    check(f"T8 pooled k={lbl} (raw pooling)", val, POOLED8[j], nd=2 if lbl != "r250" else 3)

# ============================================================ Table 6 (tab:misrank)
pool_single = mis[(mis.config == "single") & (mis.city.str.lower() == "pooled")]
pool_multi = mis[(mis.config == "multi") & (mis.city.str.lower() == "pooled")]
if len(pool_single):
    r = pool_single.iloc[0]
    check("T6 single base rate 41%", r.base_rate_k1, 0.41)
    check("T6 single AUC expH", r.auc_redund_expH, 0.55)
    check("T6 single AUC rpe'", r.auc_redund_rpe_prime, 0.56)
    check("T6 single AUC Li", r.auc_redund_Li_div, 0.79)
    check("T6 single top1/3 expH", r.topthird_k1_expH, 0.36)
    check("T6 single top1/3 rpe'", r.topthird_k1_rpe_prime, 0.35)
    check("T6 single top1/3 Li", r.topthird_k1_Li_div, 0.12)
    check("T6 single n=1804", r.n, 1804, nd=0)
else:
    info("T6 single pooled row", "NOT FOUND in misranking_multientry_summary.csv")
if len(pool_multi):
    r = pool_multi.iloc[0]
    check("T6 multi base rate 13%", r.base_rate_k1, 0.13)
    check("T6 multi AUC expH", r.auc_redund_expH, 0.62)
    check("T6 multi AUC rpe'", r.auc_redund_rpe_prime, 0.60)
    check("T6 multi AUC Li", r.auc_redund_Li_div, 0.87)
    check("T6 multi top1/3 expH", r.topthird_k1_expH, 0.08)
    check("T6 multi top1/3 rpe'", r.topthird_k1_rpe_prime, 0.09)
    check("T6 multi top1/3 Li", r.topthird_k1_Li_div, 0.007, nd=3)
    check("T6 multi n=1819", r.n, 1819, nd=0)
else:
    info("T6 multi pooled row", "NOT FOUND in misranking_multientry_summary.csv")

# K-sensitivity claim: Li AUC in 0.75–0.81 for K in {5,15,30,50}, n=300
info("K-sens Li AUC range (claimed 0.75-0.81)", f"{ksens.auc_Li.min():.3f}-{ksens.auc_Li.max():.3f} (n={ksens.n.iloc[0]})")

# ============================================================ Table 9 (tab:external) hotspot block
T9 = {
    ("Truck-crash hotspot", "cut"): (0.50, 0.93),
    ("Truck-crash hotspot", "DEB"): (0.75, 4.11),
    ("311 complaint hotspot", "cut"): (0.50, 0.69),
    ("311 complaint hotspot", "DEB"): (0.62, 1.95),
}
for _, row in ext.iterrows():
    key = (row.outcome, "cut" if "cut" in row.score else "DEB")
    if key in T9:
        e_auc, e_lift = T9[key]
        check(f"T9 {key[0]} {key[1]} AUC", row.AUC, e_auc)
        check(f"T9 {key[0]} {key[1]} lift", row.lift, e_lift)
info("T9 SPOF vs DEB row (0.34/0.75)", "NOT persisted in any CSV -> produced by E-EXT (external_spof_stats.csv)")

# ============================================================ Table 10 (healthcare)
T10 = {
    "Amsterdam": (146, 0.14, 0.12, 0.88, 3),
    "Barcelona": (270, 0.13, 0.12, 0.88, 3),
    "Paris": (540, 0.14, 0.11, 0.88, 3),
    "Seattle": (185, 0.06, 0.06, 0.94, 3),
    "New York City": (997, 0.04, 0.04, 0.96, 4),
}
for city, exp in T10.items():
    for orient, ei in (("AD", 1), ("DA", 2)):
        row = hc[(hc.city == cname[city]) & (hc.orientation == orient)]
        if row.empty:
            continue
        r = row.iloc[0]
        if orient == "AD":
            check(f"T10 {city} n_access", r.n_access, exp[0], nd=0)
        check(f"T10 {city} {orient} w1", r.w1, exp[ei])
        if orient == "DA":
            check(f"T10 {city} DA w2", r.w2, exp[3])
            check(f"T10 {city} med", r.med_kappa, exp[4], nd=0)
for o, expv in (("AD", 0.09), ("DA", 0.09)):
    row = hc[(hc.city == "POOLED") & (hc.orientation == o)]
    if len(row):
        check(f"T10 pooled w1 {o}", row.iloc[0].w1, expv)
    else:
        checks.append(("INFO", f"T10 pooled w1 {o}", "POOLED row missing", expv))

# ============================================================ §4.5 inline robustness numbers
# popweight: pooled block-scale 0.074 -> 0.096 ; single-entry 0.31 -> 0.35 (DA); POOLED rows persisted
for k, e_poi, e_pop in ((3, 0.074, 0.096), (1, 0.313, 0.353)):
    row = pop[(pop.city == "POOLED") & (pop.orientation == "DA") & (pop.k == k)]
    if len(row):
        check(f"§4.5 popweight k{k} POI pooled", row.iloc[0].w1_poi, e_poi, nd=3)
        check(f"§4.5 popweight k{k} POP pooled", row.iloc[0].w1_pop, e_pop, nd=3)
# node-disjoint: pooled 0.076 vs 0.074 (k3), 0.315 vs 0.313 (k1); POOLED rows persisted
for k, expnd, exped in ((3, 0.076, 0.074), (1, 0.315, 0.313)):
    row = nod[nod.city == "POOLED"] if "city" in nod else nod
    row = row[row.k == k]
    if len(row):
        check(f"§4.5 node-disjoint k{k} pooled", row.iloc[0].w1, expnd, nd=3)
    g = pdm[(pdm.orientation == "DA") & (pdm.k == k)]
    check(f"§4.5 edge-disjoint k{k} pooled (raw)", pool_share(g, 1), exped, nd=3)
# physical: way-disjoint certified 79% k3 / 82% k1 (weighted), Seattle k3 uncertified 57%
for k, expv in ((3, 0.79), (1, 0.82)):
    sub = phy[phy.k == k]
    check(f"§4.5 way-disjoint certified k{k} (n-wt zones)", (sub.w_witness * sub.n_k2_zones).sum() / sub.n_k2_zones.sum(), expv)
sea = phy[(phy.k == 3) & (phy.city.str.contains("Seattle"))]
if len(sea):
    check("§4.5 Seattle k3 uncertified 57%", sea.iloc[0].w_affected, 0.57)
# unweighted vs weighted single-entry: 0.33 vs 0.31
g = pdm[(pdm.orientation == "DA") & (pdm.k == 1)]
check("§4.5 unweighted single-entry 0.33", (g.kappa == 1).mean(), 0.33)

# ============================================================ D1/D2 diagnostics (k=3 DA)
g = pdm[(pdm.orientation == "DA") & (pdm.k == 3)]
real = g[g.kappa < KCAP]
colocated = g[g.kappa >= KCAP]
info("D1: real kappa max (k=3 DA)", int(real.kappa.max()))
info("D1: real kappa p90/p95/p99 (k=3 DA)", tuple(int(x) for x in np.percentile(real.kappa, [90, 95, 99])))
info("D2: co-located zones (kappa==KCAP, k=3 DA)", f"{len(colocated)} zones, {100 * len(colocated) / len(g):.1f}% count, {100 * colocated.w.sum() / g.w.sum():.1f}% weighted")
g1 = pdm[(pdm.orientation == "DA") & (pdm.k == 1)]
info("D2: co-located zones (k=1 DA)", f"{(g1.kappa >= KCAP).sum()} zones")
info("claim 'at most four' (Remark 3.3)", f"WRONG at k=3 (max {int(real.kappa.max())}); k=1 real max = {int(g1.kappa[g1.kappa < KCAP].max())}")

# ============================================================ novelty round (Dec 2026)
# Index audit against published indices, scale sweep, generator grid, union flow.
# Sources: index_published.py, index_envelope.py, index_envelope_analysis.py.
ips = pd.read_csv(R / "index_published_summary.csv")
ipd = pd.read_csv(R / "index_published_perdemand.csv")
iet = pd.read_csv(R / "index_envelope_temperature.csv")
ieg = pd.read_csv(R / "index_envelope_grid.csv")
ieu = pd.read_csv(R / "index_envelope_union.csv")
iel = pd.read_csv(R / "index_envelope_length.csv")


def _ps(cfg, idx, scope="all"):
    return ips[(ips.config == cfg) & (ips["index"] == idx) & (ips.scope == scope)].iloc[0]


def _tt(cfg, idx):
    return iet[(iet.config == cfg) & (iet["index"] == idx)]


def _len(cfg, idx, stratum="all"):
    return iel[(iel.config == cfg) & (iel["index"] == idx) & (iel.stratum == stratum)].iloc[0]


# --- tab:misrank, published indices (effective routes tau=1.4, shortest paths, DiverCity)
for cfg, auc, ap, ge2, ge10 in (("single", 0.49, 0.40, 0.46, 0.08), ("multi", 0.44, 0.12, 0.55, 0.10)):
    r = _ps(cfg, "ln_eff_t14")
    check(f"N §5.2 effective routes AUC {cfg}", r.auc, auc)
    check(f"N §5.2 effective routes AP {cfg}", r.ap_spof, ap)
    check(f"N §5.2 effective routes Conf {cfg}", r.safe_cov, 0.00)
    check(f"N §5.2 share k1 with >=2 effective routes {cfg}", r.share_k1_ge2, ge2)
    check(f"N §5.2 share k1 with >=10 effective routes {cfg}", r.share_k1_ge10, ge10)
    check(f"N §5.2 shortest paths AUC {cfg}", _ps(cfg, "n_short").auc, 0.50)
check("N §5.2 median effective routes k1 multi", _ps("multi", "ln_eff_t14").median_count_k1, 2, nd=0)
check("N §5.2 median effective routes k2+ multi", _ps("multi", "ln_eff_t14").median_count_k2plus, 1, nd=0)
check("N §5.2 shortest paths: max multiplicity is one", ipd.n_short.max(), 1, nd=0)
r = _ps("multi", "divercity")
check("N §5.2 DiverCity AUC multi", r.auc, 0.48)
check("N §5.2 DiverCity AP multi", r.ap_spof, 0.12)
check("N §5.2 DiverCity Conf multi", r.safe_cov, 0.00)
# supplement tab:published: variants, non-co-located scope
for cfg, vals in (("single", {"ln_eff_none": (0.50, 0.51, 0.60), "ln_eff_t14": (0.49, 0.50, 0.46),
                              "ln_eff_t15": (0.49, 0.50, 0.47)}),
                  ("multi", {"ln_eff_none": (0.44, 0.45, 0.70), "ln_eff_t14": (0.44, 0.45, 0.55),
                             "ln_eff_t15": (0.44, 0.45, 0.55)})):
    for idx, (a_all, a_nc, ge2) in vals.items():
        check(f"N EC published {idx} AUC all {cfg}", _ps(cfg, idx).auc, a_all)
        check(f"N EC published {idx} AUC nc {cfg}", _ps(cfg, idx, "non_colocated").auc, a_nc)
        check(f"N EC published {idx} share>=2 {cfg}", _ps(cfg, idx).share_k1_ge2, ge2)
check("N EC DiverCity AUC nc multi", _ps("multi", "divercity", "non_colocated").auc, 0.49)

# --- overlap-penalised count of Chan et al. 2021 (index_overlap_count.py)
iov = pd.read_csv(R / "index_overlap_summary.csv")
iop = pd.read_csv(R / "index_overlap_perdemand.csv")


def _ov(cfg, idx, scope="all"):
    return iov[(iov.config == cfg) & (iov["index"] == idx) & (iov.scope == scope)].iloc[0]


for cfg, auc, ap, conf in (("single", 0.52, 0.42, 0.03), ("multi", 0.57, 0.16, 0.03)):
    r = _ov(cfg, "chan_unordered")
    check(f"N §5.2 overlap-penalised count AUC {cfg}", r.auc, auc)
    check(f"N §5.2 overlap-penalised count AP {cfg}", r.ap_spof, ap)
    check(f"N §5.2 overlap-penalised count Conf {cfg}", r.safe_cov, conf)
    check(f"N §5.2 overlap-penalised count: share k1 with >=2 {cfg}", r.share_k1_ge2, 0.00)
    check(f"N EC overlap-penalised count AUC nc {cfg}", _ov(cfg, "chan_unordered", "non_colocated").auc, auc)
    check(f"N EC ordered-pair reading within 0.01 AUC {cfg}",
          abs(_ov(cfg, "chan_ordered").auc - r.auc) <= 0.0125, 1, nd=0)
check("N EC enumeration vs counting: mismatches", iov.count_mismatch_vs_published_script.iloc[0], 0, nd=0)
check("N EC max effective routes enumerated", iop.n_reasonable.max(), 1679, nd=0)
check("N EC no demand hit the enumeration cap", iov.n_capped.sum(), 0, nd=0)

# --- path-size count of Li et al. 2024 (index_pathsize.py)
ipz = pd.read_csv(R / "index_pathsize_summary.csv")


def _pz(cfg, scope="all"):
    return ipz[(ipz.config == cfg) & (ipz.scope == scope)].iloc[0]


for cfg, auc, ap, conf, auc_nc, ge2 in (("single", 0.51, 0.41, 0.01, 0.52, 0.01),
                                        ("multi", 0.50, 0.13, 0.03, 0.51, 0.00)):
    r = _pz(cfg)
    check(f"N §5.2 path-size count AUC {cfg}", r.auc, auc)
    check(f"N §5.2 path-size count AP {cfg}", r.ap_spof, ap)
    check(f"N §5.2 path-size count Conf {cfg}", r.safe_cov, conf)
    check(f"N §5.2 path-size count: fewer than 1% of k1 score >=2 {cfg}", r.share_k1_ge2 < 0.01, 1, nd=0)
    check(f"N EC path-size count AUC nc {cfg}", _pz(cfg, "non_colocated").auc, auc_nc)
    check(f"N EC path-size count share k1 with >=2 {cfg}", r.share_k1_ge2, ge2)
    check(f"N EC path-size count never exceeds the route count {cfg}", r.le_count, 1, nd=0)
check("N EC path-size route sets = overlap-count route sets: mismatches",
      ipz.count_mismatch_vs_overlap_script.iloc[0], 0, nd=0)
check("N EC path-size: no demand hit the enumeration cap", ipz.n_capped.sum(), 0, nd=0)
pool_auc = [_ps(c, "ln_eff_t14").auc for c in ("single", "multi")] + [_ps("multi", "divercity").auc] + \
           [_ov(c, "chan_unordered").auc for c in ("single", "multi")] + \
           [_pz(c).auc for c in ("single", "multi")]
check("N §1 route-count indices AUC range, min", min(pool_auc), 0.44)
check("N §1 route-count indices AUC range, max", max(pool_auc), 0.57)

# --- trip length (non-co-located demands)
for cfg, auc_len, ratio in (("single", 0.62, 1.4), ("multi", 0.71, 1.9)):
    r = _len(cfg, "L1")
    check(f"N §5.2 trip length alone AUC for SPOF {cfg}", r.auc_spof_by_length, auc_len)
    check(f"N §5.2 median L1 ratio k1/k2+ {cfg}", r.median_L1_k1 / r.median_L1_k2plus, ratio, nd=1)
strata = ("short", "mid", "long")
eff = [_len(c, "ln_eff_t14", st).auc for c in ("single", "multi") for st in strata]
check("N §5.2 effective routes within terciles, min", min(eff), 0.49)
check("N §5.2 effective routes within terciles, max", max(eff), 0.58)
dcv = [_len("multi", "divercity", st).auc for st in strata]
check("N §5.2 DiverCity within terciles, min", min(dcv), 0.58)
check("N §5.2 DiverCity within terciles, max", max(dcv), 0.65)
dvv = [_len(c, "div", st).auc for c in ("single", "multi") for st in strata]
check("N §5.2 dissimilarity within terciles, min", min(dvv), 0.81)
check("N §5.2 dissimilarity within terciles, max", max(dvv), 0.94)
for cfg, exp in (("single", (0.52, 0.57, 0.54, 0.81, 0.88, 0.83)), ("multi", (0.49, 0.58, 0.50, 0.89, 0.94, 0.91))):
    for j, st in enumerate(strata):
        check(f"N EC tercile {st} effective routes {cfg}", _len(cfg, "ln_eff_t14", st).auc, exp[j])
        check(f"N EC tercile {st} dissimilarity {cfg}", _len(cfg, "div", st).auc, exp[3 + j])
for st, exp in zip(strata, (0.58, 0.65, 0.63)):
    check(f"N EC tercile {st} DiverCity multi", _len("multi", "divercity", st).auc, exp)
check("N EC dissimilarity AUC nc single", _len("single", "div").auc, 0.79)
check("N EC dissimilarity AUC nc multi", _len("multi", "div").auc, 0.87)

# --- generic aggregations over the scale of the Gibbs weights (tab:misrank, tab:scale)
for cfg, lo, hi, eta1, conf in (("single", 0.43, 0.59, 0.55, 0.00), ("multi", 0.34, 0.65, 0.62, 0.03)):
    t = _tt(cfg, "expH")
    check(f"N §5.2 e^H AUC min over scales {cfg}", t.auc.min(), lo)
    check(f"N §5.2 e^H AUC max over scales {cfg}", t.auc.max(), hi)
    check(f"N §5.2 e^H AUC at eta=1 {cfg}", t[(t.scale == "abs") & np.isclose(t.value, 1.0)].auc.iloc[0], eta1)
    check(f"N §5.2 e^H best Conf over scales {cfg}", t.safe_cov.max(), conf)
for cfg, eta1, best, conf, div_auc, div_ap, div_conf in (
        ("single", 0.56, 0.79, 0.18, 0.79, 0.68, 0.18), ("multi", 0.60, 0.87, 0.30, 0.87, 0.48, 0.23)):
    t = _tt(cfg, "rpe")
    check(f"N §5.2 RPE' AUC at eta=1 {cfg}", t[(t.scale == "abs") & np.isclose(t.value, 1.0)].auc.iloc[0], eta1)
    check(f"N §5.2 RPE' best AUC over scales {cfg}", t.auc.max(), best)
    check(f"N §5.2 RPE' best Conf over scales {cfg}", t.safe_cov.max(), conf)
    d = _tt(cfg, "div").iloc[0]
    check(f"N §5.2 dissimilarity AUC {cfg}", d.auc, div_auc)
    check(f"N §5.2 dissimilarity AP {cfg}", d.ap_spof, div_ap)
    check(f"N §5.2 dissimilarity Conf {cfg}", d.safe_cov, div_conf)
    check(f"N §5.2 D Conf {cfg}", _tt(cfg, "D").iloc[0].safe_cov, 1.00)
SCALE = {("abs", 1.0): (0.55, 0.56, 0.62, 0.60), ("abs", 0.3): (0.56, 0.58, 0.64, 0.63),
         ("abs", 0.1): (0.56, 0.60, 0.64, 0.66), ("abs", 0.03): (0.57, 0.66, 0.65, 0.72),
         ("abs", 0.01): (0.59, 0.73, 0.65, 0.80), ("abs", 0.003): (0.59, 0.79, 0.65, 0.86),
         ("abs", 0.001): (0.59, 0.79, 0.65, 0.87), ("rel", 0.3): (0.43, 0.72, 0.34, 0.75),
         ("rel", 1.0): (0.43, 0.62, 0.34, 0.62), ("rel", 3.0): (0.44, 0.54, 0.40, 0.53),
         ("rel", 10.0): (0.48, 0.52, 0.52, 0.52), ("rel", 30.0): (0.51, 0.51, 0.55, 0.50),
         ("rel", 100.0): (0.51, 0.51, 0.56, 0.50), ("rel", 300.0): (0.51, 0.51, 0.55, 0.50),
         ("rel", 1000.0): (0.52, 0.52, 0.55, 0.51)}
for (sc, v), exp in SCALE.items():
    j = 0
    for cfg in ("single", "multi"):
        for idx in ("expH", "rpe"):
            t = iet[(iet.config == cfg) & (iet["index"] == idx) & (iet.scale == sc) & np.isclose(iet.value, v)]
            check(f"N EC tab:scale {sc}={v:g} {idx} {cfg}", t.auc.iloc[0], exp[j])
            j += 1

# --- tab:envelope: D and dissimilarity on the same generator grid (multi-entry, all instances)
GRID = {  # generator: (covD K3,K5,K15, aucD K3,K15, aucDiv K3,K15, confDiv K3,K15)
    "ipsp_rho4": (0.97, 1.00, 1.00, 0.98, 1.00, 0.85, 0.87, 0.43, 0.23),
    "ipsp_rho125": (0.55, 0.81, 1.00, 0.77, 1.00, 0.65, 0.74, 0.17, 0.10),
    "yen": (0.17, 0.27, 0.44, 0.58, 0.72, 0.74, 0.72, 0.25, 0.13),
    "eps25": (0.07, 0.13, 0.20, 0.54, 0.60, 0.61, 0.62, 0.13, 0.09),
    "eps10": (0.05, 0.08, 0.10, 0.52, 0.55, 0.54, 0.51, 0.01, 0.01),
}
ga = ieg[ieg.scope == "all"]
for gen, e in GRID.items():
    g = ga[ga.generator == gen].set_index("K")
    for K, x in zip((3, 5, 15), e[0:3]):
        check(f"N T-envelope cov D {gen} K{K}", g.loc[K].safe_cov_D, x)
    for K, x in zip((3, 15), e[3:5]):
        check(f"N T-envelope AUC D {gen} K{K}", g.loc[K].auc_D, x)
    for K, x in zip((3, 15), e[5:7]):
        check(f"N T-envelope AUC dissim {gen} K{K}", g.loc[K].auc_div, x)
    for K, x in zip((3, 15), e[7:9]):
        check(f"N T-envelope Conf dissim {gen} K{K}", g.loc[K].safe_cov_div, x)
check("N T-envelope instances, penalized rows", ga[ga.generator == "ipsp_rho4"].n.iloc[0], 1819, nd=0)
check("N T-envelope instances, Yen and eps rows", ga[ga.generator == "yen"].n.iloc[0], 776, nd=0)
check("N §5.2 rho4: max Conf of dissimilarity", ga[ga.generator == "ipsp_rho4"].safe_cov_div.max(), 0.43)
check("N §5.2 Yen K3 AP dissimilarity", ga[(ga.generator == "yen") & (ga.K == 3)].ap_spof_div.iloc[0], 0.30)
check("N §5.2 Yen K3 AP D", ga[(ga.generator == "yen") & (ga.K == 3)].ap_spof_D.iloc[0], 0.15)
eps = ga[ga.generator.isin(["eps10", "eps25"])]
check("N §5.2 eps budgets: dissimilarity AUC min", eps.auc_div.min(), 0.51)
check("N §5.2 eps budgets: dissimilarity AUC max", eps.auc_div.max(), 0.62)
check("N §5.2 eps budgets: D coverage min", eps.safe_cov_D.min(), 0.05)
check("N §5.2 eps budgets: D coverage max", eps.safe_cov_D.max(), 0.20)

# --- union flow U against D (non-co-located demands; supplement tab:union)
check("N soundness: violations of U<=kappa, all cells", ieu.violations_U.sum(), 0, nd=0)
check("N soundness: violations of D<=kappa, all cells", ieu.violations_D.sum(), 0, nd=0)
check("N §5.2 U vs D: max verdict differences in a cell", ieu.n_verdict_differs.max(), 12, nd=0)
u = ieu[(ieu.config == "multi") & (ieu.generator == "ipsp_rho4") & (ieu.K == 15)].iloc[0]
check("N §5.2 audit cell: demands", u.n, 1764, nd=0)
check("N §5.2 audit cell: verdict differences", u.n_verdict_differs, 0, nd=0)
check("N §5.2 audit cell: U = kappa share", u.share_U_eq_kappa, 0.997, nd=3)
check("N §5.2 audit cell: D = kappa share", u.share_D_eq_kappa, 0.976, nd=3)
UNION = [  # config, generator, K, n, covD, covU, differ, D=kappa, U=kappa (supplement table)
    ("single", "ipsp_rho4", 3, 1770, 0.957, 0.968, 12, 0.808, 0.815),
    ("single", "ipsp_rho4", 5, 1770, 0.998, 1.000, 2, 0.947, 0.961),
    ("single", "ipsp_rho4", 15, 1770, 1.000, 1.000, 0, 1.000, 1.000),
    ("multi", "ipsp_rho4", 3, 1764, 0.967, 0.974, 11, 0.486, 0.491),
    ("multi", "ipsp_rho4", 5, 1764, 1.000, 1.000, 0, 0.719, 0.745),
    ("multi", "ipsp_rho4", 15, 1764, 1.000, 1.000, 0, 0.976, 0.997),
    ("multi", "ipsp_rho125", 3, 1764, 0.532, 0.540, 12, 0.253, 0.255),
    ("multi", "ipsp_rho125", 5, 1764, 0.806, 0.809, 5, 0.378, 0.381),
    ("multi", "ipsp_rho125", 15, 1764, 0.999, 0.999, 0, 0.790, 0.806),
    ("multi", "yen", 3, 742, 0.125, 0.125, 0, 0.152, 0.152),
    ("multi", "yen", 5, 742, 0.226, 0.226, 0, 0.171, 0.171),
    ("multi", "yen", 15, 742, 0.412, 0.413, 1, 0.247, 0.249),
    ("multi", "eps25", 3, 742, 0.078, 0.078, 0, 0.150, 0.150),
    ("multi", "eps25", 5, 742, 0.136, 0.136, 0, 0.159, 0.159),
    ("multi", "eps25", 15, 742, 0.214, 0.214, 0, 0.179, 0.179),
    ("multi", "eps10", 3, 742, 0.051, 0.051, 0, 0.143, 0.143),
    ("multi", "eps10", 5, 742, 0.080, 0.080, 0, 0.147, 0.147),
    ("multi", "eps10", 15, 742, 0.106, 0.106, 0, 0.151, 0.151),
]
for cfg, gen, K, n, cD, cU, dif, eD, eU in UNION:
    r = ieu[(ieu.config == cfg) & (ieu.generator == gen) & (ieu.K == K)].iloc[0]
    tag = f"N EC tab:union {cfg} {gen} K{K}"
    check(tag + " n", r.n, n, nd=0)
    check(tag + " cov D", r.cov_D, cD, nd=3)
    check(tag + " cov U", r.cov_U, cU, nd=3)
    check(tag + " differ", r.n_verdict_differs, dif, nd=0)
    check(tag + " D=kappa", r.share_D_eq_kappa, eD, nd=3)
    check(tag + " U=kappa", r.share_U_eq_kappa, eU, nd=3)


# ============================================================ report
fails = [c for c in checks if c[0] == "FAIL"]
for st, label, got, exp in checks:
    mark = {"PASS": "  ok ", "FAIL": " FAIL", "INFO": " info"}[st]
    print(f"[{mark}] {label:55s} computed={got}  expected={exp}")
print(f"\n{len([c for c in checks if c[0]=='PASS'])} pass, {len(fails)} fail, "
      f"{len([c for c in checks if c[0]=='INFO'])} info")
sys.exit(1 if fails else 0)
