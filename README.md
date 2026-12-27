# Somatic *SETD2* Mutations and Palbociclib Resistance in HR+/HER2− Metastatic Breast Cancer

Reproducibility repository, standalone variant classifier, and retrospective validation protocol accompanying:

> **Mastalerz, K. (2026).** *Clonal Somatic SETD2 Mutations Are Associated with Rapid Palbociclib Treatment Failure in HR+/HER2− Metastatic Breast Cancer.*  
> Zenodo archive: https://doi.org/10.5281/zenodo.25108329

## Overview

In microsatellite-stable HR+/HER2− metastatic breast cancer patients initiating first-exposure palbociclib after sequencing in MSK-CHORD (*n* = 882, *n*_mut = 16), pre-treatment somatic *SETD2* mutations (~1.8% prevalence) are associated with rapid treatment failure:

- **Overall survival (OS):** median 11.03 vs. 45.07 months (log-rank *p* = 1.95 × 10⁻¹⁰; 48-month RMST −19.86 months [−25.79 to −13.56]); baseline-clean 22-covariate L2-Cox **HR = 3.66 [2.11–6.36], *p* = 3.79 × 10⁻⁶** (unpenalized **HR = 3.74**, exact 4-term Firth **HR = 3.84**).
- **Real-world progression-free survival (rwPFS):** 16/16 progressed; median 2.37 vs. 8.41 months (log-rank *p* = 1.30 × 10⁻⁶); baseline-clean 22-covariate L2-Cox **HR = 2.57 [1.51–4.36], *p* = 4.83 × 10⁻⁴**.
- **Confounder sensitivity:** persists in strictly non-hypermutated **`TMB < 10`** (*n* = 830, *n*_mut = 9: OS **HR = 2.57, *p* = 0.011**; rwPFS **HR = 3.08, *p* = 0.0012**), strictly **`TP53`-WT & `RB1`-WT** (*n* = 648, *n*_mut = 8: OS **HR = 3.96, *p* = 0.0012**), and purity-adjusted **`CCF >= 0.50`** (*n* = 13: OS **HR = 4.37, *p* = 7.79 × 10⁻⁷**).
- **Specificity controls:** originates strictly in pre-drug biopsies (`D0 > 0`, OS HR = 3.99, *p* = 6.67 × 10⁻⁶ vs. on/post-drug HR = 0.74, *p* = 0.678); 10/10 size-matched chromatin controls null (*p* = 0.34–0.96); 3 deduplicated non-palbociclib HR+ cohorts null (*N* = 2,765, HR = 0.28–1.11).

Because discovery mutant counts are modest (*n* = 16), direct palbociclib-versus-abemaciclib interaction is underpowered (*p* = 0.292), and external non-MSK palbociclib duration-on-treatment (`brca_mbcproject_2022`, *n*_mut = 5) is a non-significant directional trend (*p* = 0.224), this work is an exploratory retrospective hypothesis requiring validation in larger real-world registries (Flatiron–Foundation Medicine, Tempus xT/xF+, Guardant360 700+) and randomized trials.

## Repository Contents

| File | Description |
| :--- | :--- |
| `SETD2_Palbociclib_Preprint_EN.pdf` | Full 11-page preprint (Methods, Results, Limitations, Figures 1–3) |
| `Mastalerz_2026_SETD2_Palbociclib_Summary_EN.pdf` | 2-page clinical research summary |
| `SETD2_Flatiron_Tempus_Validation_SAP.pdf` | 2-page retrospective validation SAP & 3-tier variant filter for Flatiron–FMI / Tempus xT / Guardant360 700+ |
| `SETD2_Palbociclib_Supplementary_Tables.xlsx` | 8-sheet supplementary statistical tables (`S1`, `S1b`, `S2`–`S7`) |
| `reproduce_setd2_palbociclib_mskchord.py` | Standalone end-to-end verification script directly from public cBioPortal `msk_chord_2024.tar.gz` |
| `classify_setd2_variant.py` | Standalone UniProt `Q9BYW2` 3-tier *SETD2* variant classifier (`Tier_1A`, `Tier_1B`, `Tier_2`, `Tier_3`) |
| `SETD2_Variant_Tiers_Validation.csv` | Per-variant tier assignments across MSK-CHORD and `brca_dfci_2020` |
| `tests/test_classifier.py` | Unit tests verifying domain boundaries, CCF calculation, homozygous deletions, and tier precedence |

## Quickstart

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

To reproduce all baseline-clean MSK-CHORD models directly from cBioPortal (or from a local archive):

```bash
python reproduce_setd2_palbociclib_mskchord.py --out-json msk_chord_clean_results.json
python reproduce_setd2_palbociclib_mskchord.py --local-tar /path/to/msk_chord_2024.tar.gz --skip-external
```

To run the standalone 3-tier *SETD2* variant classifier in Python:

```python
from classify_setd2_variant import classify_setd2_variant

res = classify_setd2_variant(
    variant_class="Missense_Mutation",
    hgvsp="p.Q1667E",
    vaf=0.054,
    purity=10.0,
    has_3p21_loss=False,
    homdel_setd2=False,
    n_setd2_hits_in_sample=1,
    tmb=0.86,
)
print(res["tier"], res["subtier"], res["domain"], res["ccf"])
```

## License

MIT License (see `LICENSE`).
