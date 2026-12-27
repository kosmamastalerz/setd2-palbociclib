import argparse
import json
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test, proportional_hazard_test
from lifelines.utils import restricted_mean_survival_time
from scipy.optimize import minimize
from scipy.stats import chi2, fisher_exact, mannwhitneyu


def download_study(study_id: str, cache_dir: Path, local_tar: Path = None) -> Path:
    dest = cache_dir / study_id
    if dest.exists() and any(dest.rglob("data_clinical_patient.txt")):
        return dest
    cache_dir.mkdir(parents=True, exist_ok=True)
    if local_tar is not None and local_tar.exists():
        tgz = local_tar
    else:
        tgz = cache_dir / f"{study_id}.tar.gz"
        url = f"https://datahub.assets.cbioportal.org/{study_id}.tar.gz"
        if not tgz.exists() or tgz.stat().st_size < 10_000:
            req = urllib.request.Request(url, headers={"User-Agent": "SETD2Verifier/2.0"})
            with urllib.request.urlopen(req, timeout=240) as r, open(tgz, "wb") as f:
                while True:
                    buf = r.read(1 << 20)
                    if not buf:
                        break
                    f.write(buf)
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tgz, "r:gz") as tf:
        tf.extractall(dest)
    return dest


def read_cbio(study_dir: Path, filename: str) -> pd.DataFrame:
    path = next(study_dir.rglob(filename))
    return pd.read_csv(path, sep="\t", comment="#", low_memory=False)


def parse_status(s: pd.Series) -> np.ndarray:
    v = s.astype(str).str.upper()
    return v.str.startswith("1:").astype(float).where(
        v.str.startswith("1:") | v.str.startswith("0:"),
        np.where(
            v.isin(["1", "DECEASED", "PROGRESSION", "DEAD"]),
            1.0,
            np.where(v.isin(["0", "LIVING", "CENSORED", "ALIVE"]), 0.0, np.nan),
        ),
    ).values


def fit_cox(df: pd.DataFrame, dur: str, ev: str, covs: list, tgt: str, penalizer: float = 0.01, check_ph: bool = False):
    sub = df[list(dict.fromkeys([dur, ev, tgt] + covs))].dropna()
    sub = sub[sub[dur] > 0]
    keep = [tgt] + [c for c in covs if c != tgt and sub[c].nunique() >= 2 and sub[c].std() > 1e-8]
    if len(sub) < 15 or sub[tgt].nunique() < 2:
        return None
    try:
        cph = CoxPHFitter(penalizer=penalizer).fit(sub[[dur, ev] + keep], duration_col=dur, event_col=ev)
    except Exception:
        cph = CoxPHFitter(penalizer=max(penalizer, 1e-4)).fit(
            sub[[dur, ev] + keep], duration_col=dur, event_col=ev, fit_options={"step_size": 0.25}
        )
    b, se = float(cph.params_[tgt]), float(cph.standard_errors_[tgt])
    p = float(cph.summary.loc[tgt, "p"])
    hr = float(np.exp(b))
    ci = [float(np.exp(b - 1.96 * se)), float(np.exp(b + 1.96 * se))]
    ph_p = None
    if check_ph:
        ph = proportional_hazard_test(cph, sub[[dur, ev] + keep], time_transform="rank")
        ph_p = float(ph.summary.loc[tgt, "p"])
    return {
        "n": int(len(sub)),
        "events": int(sub[ev].sum()),
        "n_pos": int((sub[tgt] > 0.5).sum()),
        "events_pos": int(sub.loc[sub[tgt] > 0.5, ev].sum()),
        "hr": hr,
        "ci95": ci,
        "p": p,
        "ph_p": ph_p,
        "n_covs": int(len(keep)),
    }


def fit_firth_cox(df: pd.DataFrame, dur: str, ev: str, covs: list, tgt: str):
    sub = df[list(dict.fromkeys([dur, ev, tgt] + covs))].dropna()
    sub = sub[sub[dur] > 0].sort_values(dur, ascending=False).reset_index(drop=True)
    keep = [tgt] + [c for c in covs if c != tgt and sub[c].nunique() >= 2 and sub[c].std() > 1e-8]
    X = sub[keep].values.astype(float)
    X_sd = np.where(X.std(axis=0) > 0, X.std(axis=0), 1.0)
    X_std = X.copy()
    X_std[:, 1:] = (X[:, 1:] - X[:, 1:].mean(axis=0)) / X_sd[1:]
    e = sub[ev].values.astype(float)
    t = sub[dur].values.astype(float)
    p_dim = X_std.shape[1]

    def neg_pen_loglik(beta, X_mat):
        eta = np.clip(X_mat @ beta, -25.0, 25.0)
        w = np.exp(eta)
        S0 = np.cumsum(w)
        S1 = np.cumsum(w[:, None] * X_mat, axis=0)
        m = X_mat.shape[1]
        ev_idx = np.where(e > 0.5)[0]
        ll = float(np.sum(eta[ev_idx] - np.log(np.maximum(S0[ev_idx], 1e-30))))
        S2 = np.cumsum(w[:, None, None] * (X_mat[:, :, None] * X_mat[:, None, :]), axis=0)
        mu = S1[ev_idx] / S0[ev_idx, None]
        info = np.sum(S2[ev_idx] / S0[ev_idx, None, None] - mu[:, :, None] * mu[:, None, :], axis=0)
        sign, logdet = np.linalg.slogdet(info + 1e-10 * np.eye(m))
        pen = 0.5 * logdet if sign > 0 else -1e6
        return -(ll + pen)

    res_full = minimize(neg_pen_loglik, np.zeros(p_dim), args=(X_std,), method="BFGS")
    res_null = minimize(neg_pen_loglik, np.zeros(p_dim - 1), args=(X_std[:, 1:],), method="BFGS")
    lrt = max(0.0, 2.0 * (res_null.fun - res_full.fun))
    p_lrt = float(chi2.sf(lrt, df=1))
    return {
        "n": int(len(sub)),
        "events": int(e.sum()),
        "n_pos": int((sub[tgt] > 0.5).sum()),
        "hr": float(np.exp(res_full.x[0])),
        "p_lrt": p_lrt,
    }


def km_rmst(df: pd.DataFrame, dur: str, ev: str, tgt: str, horizons: list, n_boot: int = 500, seed: int = 42):
    sub = df[[dur, ev, tgt]].dropna()
    sub = sub[sub[dur] > 0]
    g1 = sub[sub[tgt] > 0.5]
    g0 = sub[sub[tgt] < 0.5]
    km1 = KaplanMeierFitter().fit(g1[dur], g1[ev])
    km0 = KaplanMeierFitter().fit(g0[dur], g0[ev])
    lr = logrank_test(g1[dur], g0[dur], g1[ev], g0[ev])
    rng = np.random.default_rng(seed)
    rmst_out = {}
    for tau in horizons:
        r1 = float(restricted_mean_survival_time(km1, t=tau))
        r0 = float(restricted_mean_survival_time(km0, t=tau))
        diffs = []
        d1_v, e1_v = g1[dur].values, g1[ev].values
        d0_v, e0_v = g0[dur].values, g0[ev].values
        for _ in range(n_boot):
            i1 = rng.integers(0, len(d1_v), size=len(d1_v))
            i0 = rng.integers(0, len(d0_v), size=len(d0_v))
            b1 = restricted_mean_survival_time(KaplanMeierFitter().fit(d1_v[i1], e1_v[i1]), t=tau)
            b0 = restricted_mean_survival_time(KaplanMeierFitter().fit(d0_v[i0], e0_v[i0]), t=tau)
            diffs.append(b1 - b0)
        diffs = np.array(diffs)
        rmst_out[str(tau)] = {
            "mut": round(r1, 3),
            "wt": round(r0, 3),
            "diff": round(r1 - r0, 3),
            "ci95": [round(float(np.percentile(diffs, 2.5)), 3), round(float(np.percentile(diffs, 97.5)), 3)],
        }
    return {
        "n_mut": int(len(g1)),
        "ev_mut": int(g1[ev].sum()),
        "n_wt": int(len(g0)),
        "ev_wt": int(g0[ev].sum()),
        "med_mut": None if not np.isfinite(km1.median_survival_time_) else round(float(km1.median_survival_time_), 3),
        "med_wt": None if not np.isfinite(km0.median_survival_time_) else round(float(km0.median_survival_time_), 3),
        "logrank_p": float(lr.p_value),
        "rmst": rmst_out,
    }


def add_baseline_sites(df: pd.DataFrame, ts_by_pid: dict, d0_col: str = "D0"):
    site_map = {"LIVER": "Liver", "BONE": "Bone", "CNS_BRAIN": "CNS/Brain", "LUNG": "Lung"}
    out = df.copy()
    for key, raw_label in site_map.items():
        vals = []
        for pid, d0 in zip(out["PATIENT_ID"], out[d0_col]):
            cutoff = (0.0 if pd.isna(d0) else float(d0)) + 30.0
            recs = ts_by_pid.get(pid, [])
            vals.append(1.0 if any((st == raw_label and dt <= cutoff) for st, dt in recs) else 0.0)
        out[f"BASE_MET_{key}"] = vals
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="./cbio_cache")
    ap.add_argument("--local-tar", default=None)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--skip-external", action="store_true")
    args = ap.parse_args()

    cache = Path(args.cache_dir)
    local_tar = Path(args.local_tar) if args.local_tar else None

    d_msk = download_study("msk_chord_2024", cache, local_tar=local_tar)
    pat = read_cbio(d_msk, "data_clinical_patient.txt")
    sam = read_cbio(d_msk, "data_clinical_sample.txt")
    trt = read_cbio(d_msk, "data_timeline_treatment.txt")
    prog = read_cbio(d_msk, "data_timeline_progression.txt")
    tsites = read_cbio(d_msk, "data_timeline_tumor_sites.txt")
    mut = read_cbio(d_msk, "data_mutations.txt")
    cna = read_cbio(d_msk, "data_cna.txt")
    seg = pd.read_csv(next(d_msk.rglob("data_cna_hg19.seg")), sep="\t", low_memory=False)

    sam["IS_MET"] = (sam["SAMPLE_TYPE"].astype(str).str.upper() == "METASTASIS").astype(float)
    sam = sam.drop_duplicates("PATIENT_ID", keep="first")
    df = pat.merge(sam, on="PATIENT_ID", how="inner", suffixes=("", "_S"))
    df = df[~df["MSI_TYPE"].astype(str).str.upper().str.contains("INSTABLE|MSI-H", na=False)].copy()
    msk_pids = set(df["PATIENT_ID"].astype(str))

    brca = df[df["CANCER_TYPE"].astype(str).str.contains("Breast", case=False, na=False)].copy()
    brca = brca[
        brca["HR"].astype(str).str.upper().str.contains("YES|POS", na=False)
        & brca["HER2"].astype(str).str.upper().str.contains("NO|NEG", na=False)
    ].copy()
    brca["OS_M"] = pd.to_numeric(brca["OS_MONTHS"], errors="coerce")
    brca["OS_E"] = parse_status(brca["OS_STATUS"])
    brca["AGE"] = pd.to_numeric(brca["CURRENT_AGE_DEID"], errors="coerce").fillna(58.0)
    brca["STAGE4"] = brca["STAGE_HIGHEST_RECORDED"].astype(str).str.contains("4|IV|MET", case=False, na=False).astype(float)
    brca["TMB_VAL"] = pd.to_numeric(brca["TMB_NONSYNONYMOUS"], errors="coerce").fillna(0.0).clip(lower=0)
    brca["LOG_TMB"] = np.log1p(brca["TMB_VAL"])
    brca["TMB_GE10"] = (brca["TMB_VAL"] >= 10.0).astype(float)
    brca["PURITY_RAW"] = pd.to_numeric(brca["TUMOR_PURITY"], errors="coerce")
    brca["PURITY"] = brca["PURITY_RAW"].fillna(brca["PURITY_RAW"].median())

    pm_str = brca["PRIOR_MED_TO_MSK"].astype(str).str.strip().str.lower()
    brca["PRIOR_MED_YES"] = pm_str.str.contains("prior medications to msk", na=False).astype(float)
    brca["PRIOR_MED_UNK"] = (~(pm_str.str.contains("prior medications to msk", na=False) | pm_str.str.contains("no prior", na=False))).astype(float)

    tsites["START_DATE"] = pd.to_numeric(tsites["START_DATE"], errors="coerce")
    ts_sub = tsites[tsites["PATIENT_ID"].isin(set(brca["PATIENT_ID"])) & tsites["TUMOR_SITE"].isin(["Liver", "Bone", "CNS/Brain", "Lung"])].dropna(subset=["START_DATE"])
    ts_by_pid = {}
    for pid, st_val, dt_val in zip(ts_sub["PATIENT_ID"], ts_sub["TUMOR_SITE"], ts_sub["START_DATE"]):
        ts_by_pid.setdefault(pid, []).append((st_val, float(dt_val)))

    sids = set(brca["SAMPLE_ID"])
    st = seg[seg["ID"].isin(sids)].copy()
    st["chrom"] = st["chrom"].astype(str).str.replace("^chr", "", regex=True)
    st["_len"] = (pd.to_numeric(st["loc.end"], errors="coerce") - pd.to_numeric(st["loc.start"], errors="coerce")).clip(lower=1)
    st["_val"] = pd.to_numeric(st["seg.mean"], errors="coerce")
    st["_alt"] = (st["_val"].abs() > 0.2).astype(float) * st["_len"]
    brca["FGA"] = brca["SAMPLE_ID"].map((st.groupby("ID")["_alt"].sum() / st.groupby("ID")["_len"].sum()).to_dict()).fillna(0.0)
    s3 = st[(st["chrom"] == "3") & (pd.to_numeric(st["loc.end"]) > 46.5e6) & (pd.to_numeric(st["loc.start"]) < 48.5e6)].copy()
    s3["ov"] = (np.minimum(pd.to_numeric(s3["loc.end"]), 48.5e6) - np.maximum(pd.to_numeric(s3["loc.start"]), 46.5e6)).clip(lower=0)
    brca["CN_3p21"] = brca["SAMPLE_ID"].map(((s3["_val"] * s3["ov"]).groupby(s3["ID"]).sum() / s3["ov"].groupby(s3["ID"]).sum()).to_dict())

    neg10 = ["KMT2D", "KMT2C", "ARID1A", "ARID1B", "CREBBP", "EP300", "ATM", "NF1", "NCOR1", "FAT1"]
    genes = list(dict.fromkeys(["SETD2", "RB1", "FAT1", "PTEN", "ESR1", "TP53", "PIK3CA"] + neg10))
    m_sub = mut[mut["Tumor_Sample_Barcode"].isin(sids) & mut["Hugo_Symbol"].isin(genes)].copy()
    m_sub = m_sub[~m_sub["Variant_Classification"].astype(str).isin(["Silent", "Intron", "3'UTR", "5'UTR", "3'Flank", "5'Flank", "IGR", "RNA"])]
    for g in genes:
        brca[f"{g}_MUT"] = brca["SAMPLE_ID"].isin(set(m_sub[m_sub["Hugo_Symbol"] == g]["Tumor_Sample_Barcode"])).astype(float)

    sm = m_sub[m_sub["Hugo_Symbol"] == "SETD2"].copy()
    sm["VAF"] = pd.to_numeric(sm["t_alt_count"], errors="coerce") / (
        pd.to_numeric(sm["t_alt_count"], errors="coerce") + pd.to_numeric(sm["t_ref_count"], errors="coerce")
    )
    max_vaf = sm.groupby("Tumor_Sample_Barcode")["VAF"].max().to_dict()
    cnt_mut = sm.groupby("Tumor_Sample_Barcode").size().to_dict()
    brca["SETD2_MAX_VAF"] = brca["SAMPLE_ID"].map(max_vaf)
    pur_frac = (brca["PURITY"].clip(10.0, 100.0) / 100.0)
    cn_tot = (2.0 * np.power(2.0, brca["CN_3p21"].fillna(0.0))).clip(1.0, 6.0)
    brca["SETD2_CCF"] = np.where(
        brca["SETD2_MUT"] > 0.5,
        np.clip(brca["SETD2_MAX_VAF"] * (pur_frac * cn_tot + 2.0 * (1.0 - pur_frac)) / pur_frac, 0.0, 1.0),
        0.0,
    )
    brca["SETD2_CLONAL"] = ((brca["SETD2_MUT"] > 0.5) & (brca["SETD2_MAX_VAF"] >= 0.20)).astype(float)
    brca["SETD2_SUBCLONAL"] = ((brca["SETD2_MUT"] > 0.5) & (brca["SETD2_MAX_VAF"] < 0.20)).astype(float)
    brca["SETD2_CCF_GE50"] = ((brca["SETD2_MUT"] > 0.5) & (brca["SETD2_CCF"] >= 0.50)).astype(float)
    brca["SETD2_CCF_LT50"] = ((brca["SETD2_MUT"] > 0.5) & (brca["SETD2_CCF"] < 0.50)).astype(float)
    brca["SETD2_2HIT"] = ((brca["SETD2_MUT"] > 0.5) & ((brca["CN_3p21"].fillna(0) < -0.20) | (brca["SAMPLE_ID"].map(cnt_mut).fillna(0) >= 2))).astype(float)
    brca["LOSS_3p21_ONLY"] = ((brca["CN_3p21"].fillna(0) < -0.20) & (brca["SETD2_MUT"] < 0.5)).astype(float)

    ci = cna[cna[cna.columns[0]].isin(["FGFR1", "CCNE1", "MYC"])].drop_duplicates(cna.columns[0]).set_index(cna.columns[0])
    for g in ["FGFR1", "CCNE1", "MYC"]:
        row = pd.to_numeric(ci.loc[g], errors="coerce")
        brca[f"{g}_AMP"] = brca["SAMPLE_ID"].isin(set(row[row >= 2].index)).astype(float)

    trt["START_DATE"] = pd.to_numeric(trt["START_DATE"], errors="coerce")
    t_all = trt.dropna(subset=["START_DATE"])
    p_first = t_all[t_all["AGENT"].astype(str).str.contains("PALBOCICLIB", case=False, na=False)].groupby("PATIENT_ID")["START_DATE"].min()
    a_first = t_all[t_all["AGENT"].astype(str).str.contains("ABEMACICLIB", case=False, na=False)].groupby("PATIENT_ID")["START_DATE"].min()
    r_pids = set(t_all[t_all["AGENT"].astype(str).str.contains("RIBOCICLIB", case=False, na=False)]["PATIENT_ID"])
    a_pids = set(a_first.index)
    p_pids = set(p_first.index)

    prog["START_DATE"] = pd.to_numeric(prog["START_DATE"], errors="coerce")
    if "PROGRESSION" in prog.columns:
        prog = prog[prog["PROGRESSION"].astype(str).str.upper().isin(["Y", "YES", "TRUE", "1"])]
    p_by = prog.dropna(subset=["START_DATE"]).groupby("PATIENT_ID")["START_DATE"].apply(list).to_dict()

    def build_drug_cohort(first_series: pd.Series):
        sub = brca[brca["PATIENT_ID"].isin(first_series.index)].copy()
        sub["D0"] = sub["PATIENT_ID"].map(first_series)
        prior = {}
        for pid, grp in t_all[t_all["PATIENT_ID"].isin(first_series.index)].groupby("PATIENT_ID"):
            pdates = np.sort(grp[grp["START_DATE"] < first_series[pid] - 30]["START_DATE"].values)
            prior[pid] = 0 if len(pdates) == 0 else (1 + int(np.sum(np.diff(pdates) > 21)))
        sub["PRIOR_LINES"] = sub["PATIENT_ID"].map(prior).fillna(0).astype(float)
        end_d = sub["OS_M"] * 30.4375
        sub["OS_TR_M"] = np.where(end_d > sub["D0"].clip(lower=0), (end_d - sub["D0"].clip(lower=0)) / 30.4375, sub["OS_M"])
        pm, pe = [], []
        for pid, ds, edm, oe in zip(sub["PATIENT_ID"], sub["D0"], end_d, sub["OS_E"]):
            pds = [x for x in p_by.get(pid, []) if x > ds + 14]
            if pds and (min(pds) <= edm or np.isnan(edm)):
                pm.append((min(pds) - ds) / 30.4375)
                pe.append(1.0)
            elif not np.isnan(edm) and edm > max(ds, 0):
                pm.append((edm - max(ds, 0)) / 30.4375)
                pe.append(oe)
            else:
                pm.append(np.nan)
                pe.append(np.nan)
        sub["RWPFS_M"], sub["RWPFS_E"] = pm, pe
        return add_baseline_sites(sub, ts_by_pid, d0_col="D0")

    pal = build_drug_cohort(p_first)
    abema = build_drug_cohort(a_first)

    t_pal_grp = t_all[t_all["PATIENT_ID"].isin(p_pids)].copy()
    ai_pids = set()
    fulv_pids = set()
    for pid, grp in t_pal_grp.groupby("PATIENT_ID"):
        d0 = p_first[pid]
        win = grp[(grp["START_DATE"] >= d0 - 30) & (grp["START_DATE"] <= d0 + 30)]["AGENT"].astype(str).str.upper()
        if win.str.contains("LETROZOLE|ANASTROZOLE|EXEMESTANE").any():
            ai_pids.add(pid)
        if win.str.contains("FULVESTRANT").any():
            fulv_pids.add(pid)

    p_ps = pal[pal["D0"] >= -30].copy()
    a_ps = abema[abema["D0"] >= -30].copy()

    base = ["AGE", "STAGE4", "FGA", "LOG_TMB", "IS_MET", "PURITY"]
    clin = base + ["PRIOR_LINES", "PRIOR_MED_YES", "PRIOR_MED_UNK", "BASE_MET_LIVER", "BASE_MET_BONE", "BASE_MET_CNS_BRAIN", "BASE_MET_LUNG"]
    drv9 = ["RB1_MUT", "FAT1_MUT", "PTEN_MUT", "ESR1_MUT", "TP53_MUT", "PIK3CA_MUT", "FGFR1_AMP", "CCNE1_AMP", "MYC_AMP"]
    full_covs = drv9 + clin

    out = {"cohort_counts": {"n_hr_her2n": int(len(brca)), "n_palbo_postseq30": int(len(p_ps)), "n_setd2_mut_postseq30": int((p_ps["SETD2_MUT"] > 0.5).sum())}}

    m1 = p_ps[p_ps["SETD2_MUT"] > 0.5]
    m0 = p_ps[p_ps["SETD2_MUT"] < 0.5]
    bal = {}
    for col, is_bin in [
        ("TMB_GE10", True), ("TMB_VAL", False), ("TP53_MUT", True), ("RB1_MUT", True),
        ("ESR1_MUT", True), ("PIK3CA_MUT", True), ("AGE", False), ("PRIOR_LINES", False),
        ("PRIOR_MED_YES", True), ("PRIOR_MED_UNK", True), ("BASE_MET_LIVER", True),
        ("BASE_MET_BONE", True), ("BASE_MET_CNS_BRAIN", True), ("BASE_MET_LUNG", True),
        ("PURITY", False), ("FGA", False), ("IS_MET", True),
    ]:
        if is_bin:
            a1, b1 = int((m1[col] > 0.5).sum()), int((m1[col] < 0.5).sum())
            a0, b0 = int((m0[col] > 0.5).sum()), int((m0[col] < 0.5).sum())
            _, pv = fisher_exact([[a1, b1], [a0, b0]])
            bal[col] = {"mut_n": a1, "mut_pct": round(100.0 * a1 / len(m1), 1), "wt_n": a0, "wt_pct": round(100.0 * a0 / len(m0), 1), "p": float(pv)}
        else:
            pv = float(mannwhitneyu(m1[col].dropna(), m0[col].dropna()).pvalue)
            bal[col] = {"mut_med": round(float(m1[col].median()), 2), "wt_med": round(float(m0[col].median()), 2), "p": pv}
    out["baseline_balance"] = bal

    out["primary_clean_models"] = {
        "os_full_l2": fit_cox(p_ps, "OS_TR_M", "OS_E", full_covs, "SETD2_MUT", penalizer=0.01, check_ph=True),
        "os_full_unpenalized": fit_cox(p_ps, "OS_TR_M", "OS_E", full_covs, "SETD2_MUT", penalizer=0.0, check_ph=True),
        "os_full_plus_D0": fit_cox(p_ps, "OS_TR_M", "OS_E", full_covs + ["D0"], "SETD2_MUT", penalizer=0.01),
        "os_unadjusted": fit_cox(p_ps, "OS_TR_M", "OS_E", [], "SETD2_MUT", penalizer=0.0),
        "os_firth_4cov": fit_firth_cox(p_ps, "OS_TR_M", "OS_E", ["AGE", "LOG_TMB", "BASE_MET_LIVER"], "SETD2_MUT"),
        "rwpfs_full_l2": fit_cox(p_ps, "RWPFS_M", "RWPFS_E", full_covs, "SETD2_MUT", penalizer=0.01, check_ph=True),
        "rwpfs_full_unpenalized": fit_cox(p_ps, "RWPFS_M", "RWPFS_E", full_covs, "SETD2_MUT", penalizer=0.0, check_ph=True),
        "km_rmst_os": km_rmst(p_ps, "OS_TR_M", "OS_E", "SETD2_MUT", [12, 24, 36, 48]),
        "km_rmst_rwpfs": km_rmst(p_ps, "RWPFS_M", "RWPFS_E", "SETD2_MUT", [6, 12, 24]),
    }

    out["timing_clean"] = {
        "strict_pre_gt0_os": fit_cox(pal[pal["D0"] > 0], "OS_TR_M", "OS_E", full_covs, "SETD2_MUT", penalizer=0.01, check_ph=True),
        "strict_pre_gt0_rwpfs": fit_cox(pal[pal["D0"] > 0], "RWPFS_M", "RWPFS_E", full_covs, "SETD2_MUT", penalizer=0.01),
        "on_or_post_biopsy_os": fit_cox(pal[pal["D0"] < -30], "OS_TR_M", "OS_E", base + ["PRIOR_LINES", "BASE_MET_LIVER"], "SETD2_MUT", penalizer=0.01),
    }

    p_ps_wt = p_ps[p_ps["SETD2_MUT"] < 0.5]
    out["clonality_and_ccf_19cov"] = {
        "ccf_ge50_vs_wt": fit_cox(pd.concat([p_ps[p_ps["SETD2_CCF_GE50"] > 0.5], p_ps_wt]), "OS_TR_M", "OS_E", full_covs, "SETD2_CCF_GE50", penalizer=0.01),
        "ccf_lt50_vs_wt": fit_cox(pd.concat([p_ps[p_ps["SETD2_CCF_LT50"] > 0.5], p_ps_wt]), "OS_TR_M", "OS_E", full_covs, "SETD2_CCF_LT50", penalizer=0.01),
        "clonal_vaf20_vs_wt": fit_cox(pd.concat([p_ps[p_ps["SETD2_CLONAL"] > 0.5], p_ps_wt]), "OS_TR_M", "OS_E", full_covs, "SETD2_CLONAL", penalizer=0.01),
        "subclonal_vaf_lt20_vs_wt": fit_cox(pd.concat([p_ps[p_ps["SETD2_SUBCLONAL"] > 0.5], p_ps_wt]), "OS_TR_M", "OS_E", full_covs, "SETD2_SUBCLONAL", penalizer=0.01),
        "two_hit_vs_wt": fit_cox(pd.concat([p_ps[p_ps["SETD2_2HIT"] > 0.5], p_ps_wt]), "OS_TR_M", "OS_E", full_covs, "SETD2_2HIT", penalizer=0.01),
        "loss_3p21_alone": fit_cox(p_ps, "OS_TR_M", "OS_E", full_covs, "LOSS_3p21_ONLY", penalizer=0.01),
    }

    out["sensitivity_subgroups"] = {
        "tmb_lt10_os": fit_cox(p_ps[p_ps["TMB_VAL"] < 10.0], "OS_TR_M", "OS_E", full_covs, "SETD2_MUT", penalizer=0.01),
        "tmb_lt10_rwpfs": fit_cox(p_ps[p_ps["TMB_VAL"] < 10.0], "RWPFS_M", "RWPFS_E", full_covs, "SETD2_MUT", penalizer=0.01),
        "tmb_ge10_os": fit_cox(p_ps[p_ps["TMB_VAL"] >= 10.0], "OS_TR_M", "OS_E", ["AGE", "STAGE4", "BASE_MET_LIVER"], "SETD2_MUT", penalizer=0.01),
        "tmb_ge10_main_effect": fit_cox(p_ps, "OS_TR_M", "OS_E", ["AGE", "STAGE4", "BASE_MET_LIVER"], "TMB_GE10", penalizer=0.01),
        "rb1_wt_os": fit_cox(p_ps[p_ps["RB1_MUT"] < 0.5], "OS_TR_M", "OS_E", [c for c in full_covs if c != "RB1_MUT"], "SETD2_MUT", penalizer=0.01),
        "tp53_rb1_double_wt_os": fit_cox(p_ps[(p_ps["TP53_MUT"] < 0.5) & (p_ps["RB1_MUT"] < 0.5)], "OS_TR_M", "OS_E", [c for c in full_covs if c not in ["TP53_MUT", "RB1_MUT"]], "SETD2_MUT", penalizer=0.01),
        "tp53_rb1_double_wt_rwpfs": fit_cox(p_ps[(p_ps["TP53_MUT"] < 0.5) & (p_ps["RB1_MUT"] < 0.5)], "RWPFS_M", "RWPFS_E", [c for c in full_covs if c not in ["TP53_MUT", "RB1_MUT"]], "SETD2_MUT", penalizer=0.01),
        "pure_palbo_os": fit_cox(p_ps[~p_ps["PATIENT_ID"].isin(a_pids)], "OS_TR_M", "OS_E", full_covs, "SETD2_MUT", penalizer=0.01),
        "palbo_2lplus_os": fit_cox(p_ps[p_ps["PRIOR_LINES"] >= 1], "OS_TR_M", "OS_E", full_covs, "SETD2_MUT", penalizer=0.01),
        "palbo_1l_unadjusted_os": fit_cox(p_ps[p_ps["PRIOR_LINES"] == 0], "OS_TR_M", "OS_E", [], "SETD2_MUT", penalizer=0.0),
        "palbo_1l_base_liver_os": fit_cox(p_ps[p_ps["PRIOR_LINES"] == 0], "OS_TR_M", "OS_E", ["AGE", "BASE_MET_LIVER"], "SETD2_MUT", penalizer=0.0),
        "palbo_1l_mut_os_months": sorted([round(float(x), 2) for x in p_ps[(p_ps["PRIOR_LINES"] == 0) & (p_ps["SETD2_MUT"] > 0.5)]["OS_TR_M"].dropna().tolist()]),
        "palbo_ai_os": fit_cox(p_ps[p_ps["PATIENT_ID"].isin(ai_pids)], "OS_TR_M", "OS_E", full_covs, "SETD2_MUT", penalizer=0.01),
        "palbo_fulv_os": fit_cox(p_ps[p_ps["PATIENT_ID"].isin(fulv_pids)], "OS_TR_M", "OS_E", full_covs, "SETD2_MUT", penalizer=0.01),
        "abema_all_postseq30_os": fit_cox(a_ps, "OS_TR_M", "OS_E", full_covs, "SETD2_MUT", penalizer=0.01),
        "abema_first_os": fit_cox(a_ps[~a_ps["PATIENT_ID"].isin(p_pids)], "OS_TR_M", "OS_E", base + ["PRIOR_LINES", "BASE_MET_LIVER"], "SETD2_MUT", penalizer=0.01),
    }

    p_only = p_ps[~p_ps["PATIENT_ID"].isin(a_pids)].copy()
    p_only["IS_PALBO"] = 1.0
    a_only = a_ps[~a_ps["PATIENT_ID"].isin(p_pids)].copy()
    a_only["IS_PALBO"] = 0.0
    pa_comb = pd.concat([p_only, a_only], ignore_index=True)
    pa_comb["INTER"] = pa_comb["SETD2_MUT"] * pa_comb["IS_PALBO"]
    inter_pa = fit_cox(pa_comb, "OS_TR_M", "OS_E", ["SETD2_MUT", "IS_PALBO"] + clin, "INTER", penalizer=0.01)
    out["sensitivity_subgroups"]["direct_interaction_palbo_vs_abema"] = inter_pa

    drv10 = ["SETD2_MUT"] + drv9
    sub_b = p_ps[list(dict.fromkeys(["OS_TR_M", "OS_E"] + drv10 + clin))].dropna()
    sub_b = sub_b[sub_b["OS_TR_M"] > 0]
    keep_b = [c for c in drv10 + clin if sub_b[c].nunique() >= 2 and sub_b[c].std() > 1e-8]
    cph_b = CoxPHFitter(penalizer=0.01).fit(sub_b[["OS_TR_M", "OS_E"] + keep_b], duration_col="OS_TR_M", event_col="OS_E")
    bench10 = {}
    for g in drv10:
        b, se = float(cph_b.params_[g]), float(cph_b.standard_errors_[g])
        bench10[g] = {
            "n_pos": int((sub_b[g] > 0.5).sum()),
            "hr": float(np.exp(b)),
            "ci95": [float(np.exp(b - 1.96 * se)), float(np.exp(b + 1.96 * se))],
            "p": float(cph_b.summary.loc[g, "p"]),
        }
    out["ten_driver_clean_benchmark"] = bench10

    non_pal = brca[~brca["PATIENT_ID"].isin(p_pids | a_pids | r_pids)].copy()
    non_pal["D0"] = 0.0
    non_pal = add_baseline_sites(non_pal, ts_by_pid, d0_col="D0")
    non_pal["OS_TR_M"] = non_pal["OS_M"]
    non_pal["IS_PALBO"] = 0.0
    pal_arm = p_ps.copy()
    pal_arm["IS_PALBO"] = 1.0
    act_comb = pd.concat([pal_arm, non_pal], ignore_index=True)

    np_t_first = t_all[(~t_all["PATIENT_ID"].isin(p_pids | a_pids | r_pids)) & (t_all["START_DATE"] >= -30)].groupby("PATIENT_ID")["START_DATE"].min()
    non_pal_sym = build_drug_cohort(np_t_first)
    non_pal_sym["IS_PALBO"] = 0.0
    sym_comb = pd.concat([pal_arm, non_pal_sym], ignore_index=True)

    neg_ctrl_res = {}
    for g in ["SETD2"] + neg10:
        col = f"{g}_MUT"
        r_p = fit_cox(p_ps, "OS_TR_M", "OS_E", clin, col, penalizer=0.01)
        r_np = fit_cox(non_pal, "OS_TR_M", "OS_E", [c for c in clin if c != "PRIOR_LINES"], col, penalizer=0.01)
        act_comb["INTER_G"] = act_comb[col] * act_comb["IS_PALBO"]
        r_int = fit_cox(act_comb, "OS_TR_M", "OS_E", [col, "IS_PALBO"] + [c for c in clin if c != "PRIOR_LINES"], "INTER_G", penalizer=0.01)
        neg_ctrl_res[g] = {"palbo_os": r_p, "non_palbo_os": r_np, "interaction": r_int}

    sym_comb["INTER_SETD2"] = sym_comb["SETD2_MUT"] * sym_comb["IS_PALBO"]
    out["symmetric_t0_interaction"] = fit_cox(sym_comb, "OS_TR_M", "OS_E", ["SETD2_MUT", "IS_PALBO"] + clin, "INTER_SETD2", penalizer=0.01)

    act_tmb = act_comb[act_comb["TMB_VAL"] < 10.0].copy()
    act_tmb["INTER_SETD2"] = act_tmb["SETD2_MUT"] * act_tmb["IS_PALBO"]
    out["tmb_lt10_interaction"] = fit_cox(act_tmb, "OS_TR_M", "OS_E", ["SETD2_MUT", "IS_PALBO"] + [c for c in clin if c != "PRIOR_LINES"], "INTER_SETD2", penalizer=0.01)
    out["chromatin_10_controls_and_interaction"] = neg_ctrl_res

    print("=== MSK-CHORD HR+/HER2- CLEAN BASELINE VERIFICATION ===", flush=True)
    r_os = out["primary_clean_models"]["os_full_l2"]
    r_osu = out["primary_clean_models"]["os_full_unpenalized"]
    r_pfs = out["primary_clean_models"]["rwpfs_full_l2"]
    r_firth = out["primary_clean_models"]["os_firth_4cov"]
    print(f"  Clean 19-cov OS (L2=0.01) : n={r_os['n']} (mut={r_os['n_pos']}), HR={r_os['hr']:.2f} [{r_os['ci95'][0]:.2f}-{r_os['ci95'][1]:.2f}], p={r_os['p']:.2e}, PH_p={r_os['ph_p']:.3f}")
    print(f"  Clean 19-cov OS (Unpenal) : HR={r_osu['hr']:.2f} [{r_osu['ci95'][0]:.2f}-{r_osu['ci95'][1]:.2f}], p={r_osu['p']:.2e}")
    print(f"  Clean 4-cov Firth OS      : HR={r_firth['hr']:.2f}, p_LRT={r_firth['p_lrt']:.2e}")
    print(f"  Clean 19-cov rwPFS (L2)   : HR={r_pfs['hr']:.2f} [{r_pfs['ci95'][0]:.2f}-{r_pfs['ci95'][1]:.2f}], p={r_pfs['p']:.2e}, PH_p={r_pfs['ph_p']:.3f}")
    print(f"  Strict Pre-Drug (D0>0) OS : n={out['timing_clean']['strict_pre_gt0_os']['n']} (mut={out['timing_clean']['strict_pre_gt0_os']['n_pos']}), HR={out['timing_clean']['strict_pre_gt0_os']['hr']:.2f}, p={out['timing_clean']['strict_pre_gt0_os']['p']:.2e}")
    print(f"  On/Post-Drug (D0<-30) OS  : n={out['timing_clean']['on_or_post_biopsy_os']['n']} (mut={out['timing_clean']['on_or_post_biopsy_os']['n_pos']}), HR={out['timing_clean']['on_or_post_biopsy_os']['hr']:.2f}, p={out['timing_clean']['on_or_post_biopsy_os']['p']:.3f}")
    print(f"  Purity CCF>=0.50 (19-cov) : n_mut={out['clonality_and_ccf_19cov']['ccf_ge50_vs_wt']['n_pos']}, HR={out['clonality_and_ccf_19cov']['ccf_ge50_vs_wt']['hr']:.2f}, p={out['clonality_and_ccf_19cov']['ccf_ge50_vs_wt']['p']:.2e} vs CCF<0.50 HR={out['clonality_and_ccf_19cov']['ccf_lt50_vs_wt']['hr']:.2f}, p={out['clonality_and_ccf_19cov']['ccf_lt50_vs_wt']['p']:.3f}")
    print(f"  Clonal VAF>=0.20 (19-cov) : HR={out['clonality_and_ccf_19cov']['clonal_vaf20_vs_wt']['hr']:.2f}, p={out['clonality_and_ccf_19cov']['clonal_vaf20_vs_wt']['p']:.2e} | 2-Hit HR={out['clonality_and_ccf_19cov']['two_hit_vs_wt']['hr']:.2f}, p={out['clonality_and_ccf_19cov']['two_hit_vs_wt']['p']:.2e} | 3p21 alone HR={out['clonality_and_ccf_19cov']['loss_3p21_alone']['hr']:.2f}, p={out['clonality_and_ccf_19cov']['loss_3p21_alone']['p']:.3f}")
    print(f"  TMB<10 (n_mut=9)          : OS HR={out['sensitivity_subgroups']['tmb_lt10_os']['hr']:.2f} (p={out['sensitivity_subgroups']['tmb_lt10_os']['p']:.4f}) | rwPFS HR={out['sensitivity_subgroups']['tmb_lt10_rwpfs']['hr']:.2f} (p={out['sensitivity_subgroups']['tmb_lt10_rwpfs']['p']:.4f}) | Inter HR={out['tmb_lt10_interaction']['hr']:.2f} (p={out['tmb_lt10_interaction']['p']:.4f})")
    print(f"  TP53-WT & RB1-WT (mut=8)  : OS HR={out['sensitivity_subgroups']['tp53_rb1_double_wt_os']['hr']:.2f} (p={out['sensitivity_subgroups']['tp53_rb1_double_wt_os']['p']:.4f}) | RB1-WT OS HR={out['sensitivity_subgroups']['rb1_wt_os']['hr']:.2f} (p={out['sensitivity_subgroups']['rb1_wt_os']['p']:.2e})")
    print(f"  Palbo vs Non-Palbo Inter  : Std HR={neg_ctrl_res['SETD2']['interaction']['hr']:.2f} (p={neg_ctrl_res['SETD2']['interaction']['p']:.4f}) | Sym-t0 HR={out['symmetric_t0_interaction']['hr']:.2f} (p={out['symmetric_t0_interaction']['p']:.4f})")
    print(f"  Palbo vs Abema Direct Int : HR={inter_pa['hr']:.2f}, p={inter_pa['p']:.3f}")
    print(f"  1L Metastatic (n_mut=3)   : Unadj HR={out['sensitivity_subgroups']['palbo_1l_unadjusted_os']['hr']:.2f} (p={out['sensitivity_subgroups']['palbo_1l_unadjusted_os']['p']:.4f}) | Base+Liv HR={out['sensitivity_subgroups']['palbo_1l_base_liver_os']['hr']:.2f} | mut OS mo={out['sensitivity_subgroups']['palbo_1l_mut_os_months']}")
    print("\n  10 Size-Matched Chromatin Controls (Clean Baseline Palbo OS):")
    for g in neg10:
        rp = neg_ctrl_res[g]["palbo_os"]
        ri = neg_ctrl_res[g]["interaction"]
        print(f"    {g:8s}: n_mut={rp['n_pos']:3d}, Palbo HR={rp['hr']:.2f} (p={rp['p']:.3f}) | Inter HR={ri['hr']:.2f} (p={ri['p']:.4f})")

    if not args.skip_external:
        print("\n=== External Non-MSK Palbo (brca_mbcproject_2022) & METABRIC ===")
        d_mbc = download_study("brca_mbcproject_2022", cache)
        p_m = read_cbio(d_mbc, "data_clinical_patient.txt").merge(read_cbio(d_mbc, "data_clinical_sample.txt").drop_duplicates("PATIENT_ID"), on="PATIENT_ID")
        m_m = read_cbio(d_mbc, "data_mutations.txt")
        t_m = read_cbio(d_mbc, "data_timeline_treatment.txt")
        p_m = p_m[~p_m["PATIENT_ID"].astype(str).isin(msk_pids)].copy()
        s_set = set(m_m[(m_m["Hugo_Symbol"] == "SETD2") & (~m_m["Variant_Classification"].isin(["Silent", "Intron", "3'UTR", "5'UTR"]))]["Tumor_Sample_Barcode"])
        p_m["SETD2_MUT"] = p_m["SAMPLE_ID"].isin(s_set).astype(float)
        tp = t_m[t_m["AGENT"].astype(str).str.contains("PALBO", case=False, na=False)].copy()
        tp["DUR_M"] = (pd.to_numeric(tp["STOP_DATE"], errors="coerce") - pd.to_numeric(tp["START_DATE"], errors="coerce")) / 30.4375
        tp = tp.dropna(subset=["DUR_M"]).sort_values("START_DATE").drop_duplicates("PATIENT_ID")
        sub_m = p_m.merge(tp[["PATIENT_ID", "DUR_M"]], on="PATIENT_ID")
        sub_m["EV"] = 1.0
        r_mbc = fit_cox(sub_m, "DUR_M", "EV", ["SETD2_MUT"], "SETD2_MUT", penalizer=0.01)
        med1 = float(sub_m[sub_m["SETD2_MUT"] > 0.5]["DUR_M"].median())
        med0 = float(sub_m[sub_m["SETD2_MUT"] < 0.5]["DUR_M"].median())
        out["external_mbcproject"] = {**r_mbc, "med_mut": round(med1, 2), "med_wt": round(med0, 2)}
        print(f"  MBCProject Palbo DOT: n={r_mbc['n']} (mut={r_mbc['n_pos']}), median={med1:.2f} vs {med0:.2f} mo, HR={r_mbc['hr']:.2f}, p={r_mbc['p']:.3f}")

        d_met = download_study("brca_metabric", cache)
        pm = read_cbio(d_met, "data_clinical_patient.txt").merge(read_cbio(d_met, "data_clinical_sample.txt").drop_duplicates("PATIENT_ID"), on="PATIENT_ID")
        mm = read_cbio(d_met, "data_mutations.txt")
        pm["SETD2_MUT"] = pm["SAMPLE_ID"].isin(set(mm[(mm["Hugo_Symbol"] == "SETD2") & (~mm["Variant_Classification"].isin(["Silent", "Intron"]))]["Tumor_Sample_Barcode"])).astype(float)
        pm["OS_M"] = pd.to_numeric(pm["OS_MONTHS"], errors="coerce")
        pm["OS_E"] = parse_status(pm["OS_STATUS"])
        pm["AGE"] = pd.to_numeric(pm["AGE_AT_DIAGNOSIS"], errors="coerce").fillna(60.0)
        eh = pm[
            pm["ER_STATUS"].astype(str).str.upper().str.contains("POS", na=False)
            & pm["HER2_STATUS"].astype(str).str.upper().str.contains("NEG", na=False)
            & (pm["HORMONE_THERAPY"].astype(str).str.upper() == "YES")
        ]
        r_met = fit_cox(eh, "OS_M", "OS_E", ["SETD2_MUT", "AGE"], "SETD2_MUT", penalizer=0.01)
        out["external_metabric"] = r_met
        print(f"  METABRIC HR+ Endocrine: n={r_met['n']} (mut={r_met['n_pos']}), HR={r_met['hr']:.2f}, p={r_met['p']:.3f}")

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\nSaved clean baseline verification JSON to {args.out_json}")


if __name__ == "__main__":
    main()
