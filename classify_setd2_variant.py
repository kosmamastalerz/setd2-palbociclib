import argparse
import csv
import json
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter

UNIPROT_ACC = "Q9BYW2"
PROTEIN_LEN = 2564

DOMAINS = {
    "AWS": (1494, 1548),
    "SET_catalytic": (1550, 1667),
    "Post_SET": (1674, 1690),
    "WW": (2389, 2422),
    "SRI_PolII": (2457, 2564),
}

ACTIVE_SITE_RESIDUES = {
    1499, 1501, 1516, 1520, 1529, 1533, 1539,
    1560, 1561, 1562, 1603, 1604, 1605, 1628, 1629, 1631,
    1676, 1678, 1679, 1680, 1685,
    2483, 2506, 2510, 2514,
}

TRUNCATING_CLASSES = {
    "Nonsense_Mutation",
    "Frame_Shift_Del",
    "Frame_Shift_Ins",
    "Splice_Site",
    "Translation_Start_Site",
    "Nonstop_Mutation",
}

NONSYN_EXCLUDE = {
    "Silent",
    "Intron",
    "3'UTR",
    "5'UTR",
    "3'Flank",
    "5'Flank",
    "IGR",
    "RNA",
    "lincRNA",
}


def parse_aa_pos(hgvsp):
    if hgvsp is None or (isinstance(hgvsp, float) and np.isnan(hgvsp)):
        return None
    m = re.search(r"(\d+)", str(hgvsp))
    return int(m.group(1)) if m else None


def map_domain(aa_pos):
    if aa_pos is None:
        return "Unknown"
    for name, (lo, hi) in DOMAINS.items():
        if lo <= aa_pos <= hi:
            return name
    return "Outside_Domain"


def near_active_site(aa_pos, window=5):
    if aa_pos is None:
        return False
    return any(abs(aa_pos - r) <= window for r in ACTIVE_SITE_RESIDUES)


def compute_ccf(vaf, purity=None, cn_tumor=2.0):
    if vaf is None or (isinstance(vaf, float) and np.isnan(vaf)):
        return None
    if purity is None or (isinstance(purity, float) and np.isnan(purity)) or purity <= 0:
        return None
    p = float(purity)
    if p > 1.0:
        p = p / 100.0
    p = max(0.05, min(1.0, p))
    cn = float(cn_tumor) if cn_tumor is not None else 2.0
    return float(min(1.0, float(vaf) * (p * cn + 2.0 * (1.0 - p)) / p))


def classify_setd2_variant(
    variant_class=None,
    hgvsp=None,
    vaf=None,
    purity=None,
    has_3p21_loss=False,
    homdel_setd2=False,
    n_setd2_hits_in_sample=1,
    tmb=None,
):
    if bool(homdel_setd2):
        return {
            "tier": "Tier_1",
            "subtier": "Tier_1A",
            "reason": "Homozygous_SETD2_Deletion",
            "aa_pos": None,
            "domain": "Whole_Gene",
            "ccf": 1.0,
            "near_active_site": False,
        }

    vc = str(variant_class or "").strip()
    if vc in NONSYN_EXCLUDE or not vc:
        return {
            "tier": "Excluded",
            "subtier": "Excluded",
            "reason": "Synonymous_or_Noncoding",
            "aa_pos": None,
            "domain": "None",
            "ccf": None,
            "near_active_site": False,
        }

    aa_pos = parse_aa_pos(hgvsp)
    domain = map_domain(aa_pos)
    active_prox = near_active_site(aa_pos, window=5)
    cn_tumor = 1.0 if has_3p21_loss else 2.0
    ccf = compute_ccf(vaf, purity=purity, cn_tumor=cn_tumor)
    hgvsp_s = str(hgvsp or "")
    is_trunc = (vc in TRUNCATING_CLASSES) or ("*" in hgvsp_s) or ("fs" in hgvsp_s.lower())
    n_hits = int(n_setd2_hits_in_sample or 1)
    is_two_hit = bool(has_3p21_loss) or n_hits >= 2
    is_clonal = (ccf is not None and ccf >= 0.50) or (ccf is None and vaf is not None and float(vaf) >= 0.20)
    is_func_domain = domain in ("AWS", "SET_catalytic", "Post_SET", "WW", "SRI_PolII")
    tmb_high = (tmb is not None) and not (isinstance(tmb, float) and np.isnan(tmb)) and (float(tmb) >= 10.0)

    reasons = []
    if is_trunc:
        reasons.append("Truncating_LoF")
    if is_two_hit:
        reasons.append("Biallelic_2Hit")
    if is_clonal:
        reasons.append("Clonal_CCF_ge_0.50" if ccf is not None else "Clonal_VAF_ge_0.20")
    if is_func_domain:
        reasons.append(f"Domain_{domain}")
    if active_prox:
        reasons.append("Near_Active_or_SRI_Core")

    if is_trunc or is_two_hit or is_clonal:
        tier = "Tier_1"
        if is_trunc and (not is_clonal) and (not is_two_hit) and tmb_high and n_hits == 1:
            subtier = "Tier_1B"
            reasons.append("Subclonal_Truncating_TMB_ge_10")
        else:
            subtier = "Tier_1A"
    elif is_func_domain:
        tier = "Tier_2"
        subtier = "Tier_2"
    else:
        tier = "Tier_3"
        subtier = "Tier_3"
        if tmb_high:
            reasons.append("Subclonal_OutsideDomain_TMB_ge_10")
        else:
            reasons.append("Subclonal_1Hit_OutsideDomain")

    return {
        "tier": tier,
        "subtier": subtier,
        "reason": ";".join(reasons),
        "aa_pos": aa_pos,
        "domain": domain,
        "ccf": round(ccf, 3) if ccf is not None else None,
        "near_active_site": active_prox,
    }


def classify_patient_best_tier(variant_records):
    rank = {"Tier_1A": 1, "Tier_1B": 2, "Tier_2": 3, "Tier_3": 4, "Excluded": 5}
    if not variant_records:
        return "WT", "WT"
    scored = sorted(variant_records, key=lambda r: rank.get(r.get("subtier", r["tier"]), 9))
    return scored[0]["tier"], scored[0].get("subtier", scored[0]["tier"])


def km_median(df, dur_col, ev_col):
    sub = df[[dur_col, ev_col]].dropna()
    sub = sub[sub[dur_col] > 0]
    if len(sub) == 0:
        return None
    kmf = KaplanMeierFitter().fit(sub[dur_col], sub[ev_col])
    m = kmf.median_survival_time_
    return round(float(m), 2) if np.isfinite(m) else None


def fit_cox_clean(df, dur_col, ev_col, target, covs, penalizer=0.01):
    cols = [dur_col, ev_col, target] + [c for c in covs if c != target and c in df.columns]
    d = df[cols].dropna().copy()
    d = d[d[dur_col] > 0].copy()
    keep = [c for c in cols if c in (dur_col, ev_col, target) or d[c].nunique() >= 2]
    d = d[keep]
    n_pos = int((d[target] > 0).sum())
    ev_pos = int(d.loc[d[target] > 0, ev_col].sum())
    if n_pos < 2 or ev_pos < 1:
        return {"n": int(len(d)), "events": int(d[ev_col].sum()), "n_pos": n_pos, "events_pos": ev_pos, "hr": None, "ci95": None, "p": None}
    cph = CoxPHFitter(penalizer=penalizer)
    cph.fit(d, duration_col=dur_col, event_col=ev_col)
    s = cph.summary.loc[target]
    return {
        "n": int(len(d)),
        "events": int(d[ev_col].sum()),
        "n_pos": n_pos,
        "events_pos": ev_pos,
        "hr": round(float(np.exp(s["coef"])), 4),
        "ci95": [round(float(np.exp(s["coef lower 95%"])), 4), round(float(np.exp(s["coef upper 95%"])), 4)],
        "p": float(s["p"]),
    }


def validate_on_msk_chord_and_dfci(tar_path, out_json, out_csv):
    script_dir = Path(__file__).resolve().parent
    if str(script_dir) not in sys.path:
        sys.path.insert(0, str(script_dir))
    import reproduce_setd2_palbociclib_mskchord as rep

    d_msk = rep.download_study("msk_chord_2024", Path("./cbio_cache"), local_tar=(Path(tar_path) if tar_path else None))
    pat = rep.read_cbio(d_msk, "data_clinical_patient.txt")
    sam = rep.read_cbio(d_msk, "data_clinical_sample.txt")
    trt = rep.read_cbio(d_msk, "data_timeline_treatment.txt")
    prog = rep.read_cbio(d_msk, "data_timeline_progression.txt")
    tsites = rep.read_cbio(d_msk, "data_timeline_tumor_sites.txt")
    mut_df = rep.read_cbio(d_msk, "data_mutations.txt")
    cna = rep.read_cbio(d_msk, "data_cna.txt")
    seg = pd.read_csv(next(d_msk.rglob("data_cna_hg19.seg")), sep="\t", low_memory=False)

    sam["IS_MET"] = (sam["SAMPLE_TYPE"].astype(str).str.upper() == "METASTASIS").astype(float)
    sam = sam.drop_duplicates("PATIENT_ID", keep="first")
    df = pat.merge(sam, on="PATIENT_ID", how="inner", suffixes=("", "_S"))
    df = df[~df["MSI_TYPE"].astype(str).str.upper().str.contains("INSTABLE|MSI-H", na=False)].copy()
    brca = df[df["CANCER_TYPE"].astype(str).str.contains("Breast", case=False, na=False)].copy()
    brca = brca[
        brca["HR"].astype(str).str.upper().str.contains("YES|POS", na=False)
        & brca["HER2"].astype(str).str.upper().str.contains("NO|NEG", na=False)
    ].copy()
    brca["OS_M"] = pd.to_numeric(brca["OS_MONTHS"], errors="coerce")
    brca["OS_E"] = rep.parse_status(brca["OS_STATUS"])
    brca["AGE"] = pd.to_numeric(brca["CURRENT_AGE_DEID"], errors="coerce").fillna(58.0)
    brca["STAGE4"] = brca["STAGE_HIGHEST_RECORDED"].astype(str).str.contains("4|IV|MET", case=False, na=False).astype(float)
    brca["TMB_VAL"] = pd.to_numeric(brca["TMB_NONSYNONYMOUS"], errors="coerce").fillna(0.0).clip(lower=0)
    brca["LOG_TMB"] = np.log1p(brca["TMB_VAL"])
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
    seg_3p21 = ((s3["_val"] * s3["ov"]).groupby(s3["ID"]).sum() / s3["ov"].groupby(s3["ID"]).sum()).to_dict()

    genes = ["SETD2", "RB1", "FAT1", "PTEN", "ESR1", "TP53", "PIK3CA"]
    m_sub = mut_df[mut_df["Tumor_Sample_Barcode"].isin(sids) & mut_df["Hugo_Symbol"].isin(genes)].copy()
    m_sub = m_sub[~m_sub["Variant_Classification"].astype(str).isin(NONSYN_EXCLUDE)]
    for g in genes:
        brca[f"{g}_MUT"] = brca["SAMPLE_ID"].isin(set(m_sub[m_sub["Hugo_Symbol"] == g]["Tumor_Sample_Barcode"])).astype(float)

    cna_idx = cna.drop_duplicates(cna.columns[0]).set_index(cna.columns[0])
    for g in ["FGFR1", "CCNE1", "MYC"]:
        if g in cna_idx.index:
            row = pd.to_numeric(cna_idx.loc[g], errors="coerce")
            brca[f"{g}_AMP"] = brca["SAMPLE_ID"].isin(set(row[row >= 2].index)).astype(float)
        else:
            brca[f"{g}_AMP"] = 0.0
    if "SETD2" in cna_idx.index:
        srow = pd.to_numeric(cna_idx.loc["SETD2"], errors="coerce")
        homdel_sids = set(srow[srow <= -2].index)
    else:
        homdel_sids = set()
    brca["SETD2_HOMDEL"] = brca["SAMPLE_ID"].isin(homdel_sids).astype(float)

    trt["START_DATE"] = pd.to_numeric(trt["START_DATE"], errors="coerce")
    t_all = trt.dropna(subset=["START_DATE"])
    p_first = t_all[t_all["AGENT"].astype(str).str.contains("PALBOCICLIB", case=False, na=False)].groupby("PATIENT_ID")["START_DATE"].min()
    prog["START_DATE"] = pd.to_numeric(prog["START_DATE"], errors="coerce")
    if "PROGRESSION" in prog.columns:
        prog = prog[prog["PROGRESSION"].astype(str).str.upper().isin(["Y", "YES", "TRUE", "1"])]
    p_by = prog.dropna(subset=["START_DATE"]).groupby("PATIENT_ID")["START_DATE"].apply(list).to_dict()

    palbo_df = brca[brca["PATIENT_ID"].isin(p_first.index)].copy()
    palbo_df["D0"] = palbo_df["PATIENT_ID"].map(p_first)
    prior = {}
    for pid, grp in t_all[t_all["PATIENT_ID"].isin(p_first.index)].groupby("PATIENT_ID"):
        pdates = np.sort(grp[grp["START_DATE"] < p_first[pid] - 30]["START_DATE"].values)
        prior[pid] = 0 if len(pdates) == 0 else (1 + int(np.sum(np.diff(pdates) > 21)))
    palbo_df["PRIOR_LINES"] = palbo_df["PATIENT_ID"].map(prior).fillna(0).astype(float)
    end_d = palbo_df["OS_M"] * 30.4375
    palbo_df["OS_TR_M"] = np.where(end_d > palbo_df["D0"].clip(lower=0), (end_d - palbo_df["D0"].clip(lower=0)) / 30.4375, palbo_df["OS_M"])
    pm, pe = [], []
    for pid, ds, edm, oe in zip(palbo_df["PATIENT_ID"], palbo_df["D0"], end_d, palbo_df["OS_E"]):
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
    palbo_df["RWPFS_M"], palbo_df["RWPFS_E"] = pm, pe
    palbo_df = rep.add_baseline_sites(palbo_df, ts_by_pid, d0_col="D0")
    palbo_df = palbo_df[palbo_df["D0"] >= -30].copy()

    full_covs = [
        "AGE", "STAGE4", "FGA", "LOG_TMB", "IS_MET", "PURITY", "PRIOR_LINES",
        "PRIOR_MED_YES", "PRIOR_MED_UNK",
        "BASE_MET_LIVER", "BASE_MET_BONE", "BASE_MET_CNS_BRAIN", "BASE_MET_LUNG",
        "TP53_MUT", "RB1_MUT", "ESR1_MUT", "PTEN_MUT", "FAT1_MUT", "PIK3CA_MUT",
        "FGFR1_AMP", "CCNE1_AMP", "MYC_AMP",
    ]

    setd2_m = mut_df[
        (mut_df["Hugo_Symbol"] == "SETD2")
        & (~mut_df["Variant_Classification"].isin(NONSYN_EXCLUDE))
    ].copy()
    alt = pd.to_numeric(setd2_m.get("t_alt_count"), errors="coerce")
    ref = pd.to_numeric(setd2_m.get("t_ref_count"), errors="coerce")
    setd2_m["VAF"] = alt / (alt + ref)

    rows_csv = []
    tier_map = {}
    subtier_map = {}
    strict_func_map = {}

    alt_pts = palbo_df[(palbo_df["SETD2_MUT"] == 1) | (palbo_df["SETD2_HOMDEL"] == 1)].copy()
    for _, prow in alt_pts.iterrows():
        sid = prow["SAMPLE_ID"]
        sub = setd2_m[setd2_m["Tumor_Sample_Barcode"] == sid]
        cn_val = float(seg_3p21.get(sid, 0.0))
        has_3p = cn_val < -0.20
        is_hd = bool(prow["SETD2_HOMDEL"] > 0.5)
        n_hits = int(len(sub))
        v_recs = []
        if is_hd and n_hits == 0:
            res = classify_setd2_variant(homdel_setd2=True)
            v_recs.append(res)
            rows_csv.append({
                "Cohort": "MSK-CHORD_Palbo_PostSeq30",
                "Sample_ID": sid,
                "Biopsy_Timing": "Pre_or_Index_30d",
                "HGVSp": "HOMDEL",
                "Variant_Class": "Homozygous_Deletion",
                "AA_Pos": "",
                "Domain": "Whole_Gene",
                "Near_Active_Site": False,
                "VAF": "",
                "Purity_Pct": round(float(prow["PURITY"]), 1),
                "CN_3p21_log2R": round(cn_val, 3),
                "CCF": 1.0,
                "TMB": round(float(prow["TMB_VAL"]), 2),
                "Tier": res["tier"],
                "Subtier": res["subtier"],
                "Reason": res["reason"],
                "Endpoint_Months": round(float(prow["OS_TR_M"]), 2),
                "Event_or_Phenotype": f"OS_ev={int(prow['OS_E'])};rwPFS={prow['RWPFS_M']:.2f}m",
            })
        for _, mrow in sub.iterrows():
            hgvsp = mrow.get("HGVSp_Short")
            vc = mrow.get("Variant_Classification")
            vaf = float(mrow["VAF"]) if pd.notna(mrow["VAF"]) else None
            res = classify_setd2_variant(
                variant_class=vc,
                hgvsp=hgvsp,
                vaf=vaf,
                purity=prow["PURITY"],
                has_3p21_loss=has_3p,
                homdel_setd2=is_hd,
                n_setd2_hits_in_sample=n_hits,
                tmb=prow["TMB_VAL"],
            )
            v_recs.append(res)
            rows_csv.append({
                "Cohort": "MSK-CHORD_Palbo_PostSeq30",
                "Sample_ID": sid,
                "Biopsy_Timing": "Pre_or_Index_30d",
                "HGVSp": hgvsp,
                "Variant_Class": vc,
                "AA_Pos": res["aa_pos"],
                "Domain": res["domain"],
                "Near_Active_Site": res["near_active_site"],
                "VAF": round(vaf, 3) if vaf is not None else "",
                "Purity_Pct": round(float(prow["PURITY"]), 1),
                "CN_3p21_log2R": round(cn_val, 3),
                "CCF": res["ccf"] if res["ccf"] is not None else "",
                "TMB": round(float(prow["TMB_VAL"]), 2),
                "Tier": res["tier"],
                "Subtier": res["subtier"],
                "Reason": res["reason"],
                "Endpoint_Months": round(float(prow["OS_TR_M"]), 2),
                "Event_or_Phenotype": f"OS_ev={int(prow['OS_E'])};rwPFS={prow['RWPFS_M']:.2f}m",
            })
        best_t, best_st = classify_patient_best_tier(v_recs)
        tier_map[sid] = best_t
        subtier_map[sid] = best_st
        has_trunc_or_dom = any(("Truncating_LoF" in r["reason"] or "Domain_" in r["reason"] or "Homozygous" in r["reason"]) for r in v_recs)
        strict_func_map[sid] = 1 if has_trunc_or_dom else 0

    palbo_df["SETD2_TIER"] = palbo_df["SAMPLE_ID"].map(lambda x: tier_map.get(x, "WT"))
    palbo_df["SETD2_SUBTIER"] = palbo_df["SAMPLE_ID"].map(lambda x: subtier_map.get(x, "WT"))
    palbo_df["TIER_1"] = (palbo_df["SETD2_TIER"] == "Tier_1").astype(int)
    palbo_df["TIER_1A"] = (palbo_df["SETD2_SUBTIER"] == "Tier_1A").astype(int)
    palbo_df["TIER_1_2"] = palbo_df["SETD2_TIER"].isin(["Tier_1", "Tier_2"]).astype(int)
    palbo_df["TIER_3"] = (palbo_df["SETD2_TIER"] == "Tier_3").astype(int)
    palbo_df["TRUNC_OR_DOMAIN"] = palbo_df["SAMPLE_ID"].map(lambda x: strict_func_map.get(x, 0))

    df_t1 = palbo_df[palbo_df["SETD2_TIER"].isin(["WT", "Tier_1"])].copy()
    df_t12 = palbo_df[palbo_df["SETD2_TIER"].isin(["WT", "Tier_1", "Tier_2"])].copy()
    df_t3 = palbo_df[palbo_df["SETD2_TIER"].isin(["WT", "Tier_3"])].copy()
    df_fd = palbo_df[(palbo_df["SETD2_MUT"] == 0) | (palbo_df["TRUNC_OR_DOMAIN"] == 1)].copy()

    msk_summary = {
        "counts": {
            "WT": int((palbo_df["SETD2_TIER"] == "WT").sum()),
            "Tier_1": int((palbo_df["SETD2_TIER"] == "Tier_1").sum()),
            "Tier_1A": int((palbo_df["SETD2_SUBTIER"] == "Tier_1A").sum()),
            "Tier_1B": int((palbo_df["SETD2_SUBTIER"] == "Tier_1B").sum()),
            "Tier_2": int((palbo_df["SETD2_TIER"] == "Tier_2").sum()),
            "Tier_3": int((palbo_df["SETD2_TIER"] == "Tier_3").sum()),
            "SETD2_HomDel_PostSeq30": int(palbo_df["SETD2_HOMDEL"].sum()),
            "Trunc_or_FuncDomain": int(palbo_df["TRUNC_OR_DOMAIN"].sum()),
        },
        "km_median_os_by_tier": {
            t: km_median(palbo_df[palbo_df["SETD2_TIER"] == t], "OS_TR_M", "OS_E")
            for t in ("Tier_1", "Tier_2", "Tier_3", "WT")
            if (palbo_df["SETD2_TIER"] == t).any()
        },
        "km_median_rwpfs_by_tier": {
            t: km_median(palbo_df[palbo_df["SETD2_TIER"] == t], "RWPFS_M", "RWPFS_E")
            for t in ("Tier_1", "Tier_2", "Tier_3", "WT")
            if (palbo_df["SETD2_TIER"] == t).any()
        },
        "tier1_vs_wt_os": fit_cox_clean(df_t1, "OS_TR_M", "OS_E", "TIER_1", full_covs),
        "tier1_vs_wt_rwpfs": fit_cox_clean(df_t1, "RWPFS_M", "RWPFS_E", "TIER_1", full_covs),
        "tier1_2_vs_wt_os": fit_cox_clean(df_t12, "OS_TR_M", "OS_E", "TIER_1_2", full_covs),
        "tier1_2_vs_wt_rwpfs": fit_cox_clean(df_t12, "RWPFS_M", "RWPFS_E", "TIER_1_2", full_covs),
        "tier3_vs_wt_os": fit_cox_clean(df_t3, "OS_TR_M", "OS_E", "TIER_3", full_covs),
        "tier3_vs_wt_rwpfs": fit_cox_clean(df_t3, "RWPFS_M", "RWPFS_E", "TIER_3", full_covs),
        "trunc_or_domain_vs_wt_os": fit_cox_clean(df_fd, "OS_TR_M", "OS_E", "TRUNC_OR_DOMAIN", full_covs),
        "trunc_or_domain_vs_wt_rwpfs": fit_cox_clean(df_fd, "RWPFS_M", "RWPFS_E", "TRUNC_OR_DOMAIN", full_covs),
    }

    dfci_rows = []
    try:
        def fetch(url):
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            return json.loads(urllib.request.urlopen(req, timeout=20).read())
        cd_s = fetch("https://www.cbioportal.org/api/studies/brca_dfci_2020/clinical-data?clinicalDataType=SAMPLE")
        cd_p = fetch("https://www.cbioportal.org/api/studies/brca_dfci_2020/clinical-data?clinicalDataType=PATIENT")
        muts = fetch("https://www.cbioportal.org/api/molecular-profiles/brca_dfci_2020_mutations/mutations?entrezGeneId=29072&sampleListId=brca_dfci_2020_all")
        by_s, by_p = {}, {}
        for r in cd_s:
            by_s.setdefault(r["sampleId"], {"patientId": r["patientId"]})[r["clinicalAttributeId"]] = r["value"]
        for r in cd_p:
            by_p.setdefault(r["patientId"], {})[r["clinicalAttributeId"]] = r["value"]
        by_samp_muts = {}
        for m in muts:
            by_samp_muts.setdefault(m["sampleId"], []).append(m)
        for sid, mlist in sorted(by_samp_muts.items()):
            sinfo = by_s.get(sid, {})
            pinfo = by_p.get(sinfo.get("patientId", sid), {})
            pur = float(sinfo["PURITY"]) if "PURITY" in sinfo else None
            tmb = float(sinfo["TMB_NONSYNONYMOUS"]) if "TMB_NONSYNONYMOUS" in sinfo else None
            td = float(pinfo["TREATMENT _DURATION"]) / 30.4375 if "TREATMENT _DURATION" in pinfo else None
            timing_lbl = "Post_Treatment_T2" if sid.endswith("_T2") else "Pre_Treatment_T1"
            for m in mlist:
                alt_c, ref_c = m.get("tumorAltCount"), m.get("tumorRefCount")
                vaf = alt_c / (alt_c + ref_c) if (alt_c is not None and ref_c is not None and (alt_c + ref_c) > 0) else None
                res = classify_setd2_variant(
                    variant_class=m.get("mutationType"),
                    hgvsp=m.get("proteinChange"),
                    vaf=vaf,
                    purity=pur,
                    has_3p21_loss=False,
                    homdel_setd2=False,
                    n_setd2_hits_in_sample=len(mlist),
                    tmb=tmb,
                )
                row = {
                    "Cohort": "DFCI_Wander_2020_CDK46i",
                    "Sample_ID": sid,
                    "Biopsy_Timing": timing_lbl,
                    "HGVSp": m.get("proteinChange"),
                    "Variant_Class": m.get("mutationType"),
                    "AA_Pos": res["aa_pos"],
                    "Domain": res["domain"],
                    "Near_Active_Site": res["near_active_site"],
                    "VAF": round(vaf, 3) if vaf is not None else "",
                    "Purity_Pct": round(pur * 100, 1) if pur is not None else "",
                    "CN_3p21_log2R": "",
                    "CCF": res["ccf"] if res["ccf"] is not None else "",
                    "TMB": round(tmb, 2) if tmb is not None else "",
                    "Tier": res["tier"],
                    "Subtier": res["subtier"],
                    "Reason": res["reason"],
                    "Endpoint_Months": round(td, 2) if td is not None else "",
                    "Event_or_Phenotype": sinfo.get("BX_PHENOTYPE", ""),
                }
                rows_csv.append(row)
                dfci_rows.append(row)
    except Exception as e:
        dfci_rows = [{"error": str(e)}]

    out_csv_p = Path(out_csv)
    out_csv_p.parent.mkdir(parents=True, exist_ok=True)
    with out_csv_p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
        w.writeheader()
        w.writerows(rows_csv)

    spec = {
        "gene": "SETD2",
        "uniprot_accession": UNIPROT_ACC,
        "protein_length_aa": PROTEIN_LEN,
        "domains_aa": DOMAINS,
        "active_site_and_sri_core_residues": sorted(ACTIVE_SITE_RESIDUES),
        "tier_definitions": {
            "Tier_1A": "Clonal (CCF >= 0.50 or VAF >= 0.20 if purity unavailable) OR Biallelic 2-hit (mutation + 3p21.31 loss/LOH or >=2 SETD2 mutations) OR Homozygous SETD2 deletion OR Non-hypermutated Truncating LoF.",
            "Tier_1B": "Subclonal (CCF < 0.50) single-hit truncating LoF in hypermutated tumor (TMB >= 10), tracked as a dedicated sensitivity stratum.",
            "Tier_2": "Subclonal single-hit missense/in-frame variant inside canonical functional domains: AWS (1494-1548), SET catalytic (1550-1667), Post-SET (1674-1690), WW (2389-2422), or SRI Pol II-binding (2457-2564).",
            "Tier_3": "Subclonal (CCF < 0.50 and VAF < 0.20), single-hit, non-truncating variant outside canonical functional domains (likely passenger / VUS, especially when TMB >= 10).",
        },
        "msk_chord_clean_validation": msk_summary,
        "dfci_wander_2020_variants": dfci_rows,
    }
    Path(out_json).write_text(json.dumps(spec, indent=2), encoding="utf-8")
    print(json.dumps(msk_summary, indent=2))
    print("\nDFCI Wander 2020 classified variants:")
    for r in dfci_rows:
        print(" ", r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-tar", default=None)
    ap.add_argument("--out-json", default="setd2_tier_classifier_validation.json")
    ap.add_argument("--out-csv", default="SETD2_Variant_Tiers_Validation.csv")
    args = ap.parse_args()
    validate_on_msk_chord_and_dfci(args.local_tar, args.out_json, args.out_csv)


if __name__ == "__main__":
    main()
