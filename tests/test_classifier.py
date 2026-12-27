import unittest

from classify_setd2_variant import (
    classify_patient_best_tier,
    classify_setd2_variant,
    compute_ccf,
    map_domain,
    near_active_site,
    parse_aa_pos,
)


class TestSetd2Classifier(unittest.TestCase):
    def test_domain_boundaries(self):
        self.assertEqual(map_domain(1494), "AWS")
        self.assertEqual(map_domain(1548), "AWS")
        self.assertEqual(map_domain(1550), "SET_catalytic")
        self.assertEqual(map_domain(1667), "SET_catalytic")
        self.assertEqual(map_domain(1674), "Post_SET")
        self.assertEqual(map_domain(2389), "WW")
        self.assertEqual(map_domain(2457), "SRI_PolII")
        self.assertEqual(map_domain(2564), "SRI_PolII")
        self.assertEqual(map_domain(1000), "Outside_Domain")
        self.assertEqual(parse_aa_pos("p.Q1667E"), 1667)
        self.assertTrue(near_active_site(1626))
        self.assertTrue(near_active_site(2484))
        self.assertFalse(near_active_site(1000))

    def test_ccf_and_homdel(self):
        ccf_dip = compute_ccf(0.25, purity=50.0, cn_tumor=2.0)
        self.assertAlmostEqual(ccf_dip, 1.0, places=3)
        ccf_low = compute_ccf(0.063, purity=33.0, cn_tumor=2.0)
        self.assertAlmostEqual(ccf_low, 0.382, places=3)
        hd = classify_setd2_variant(homdel_setd2=True)
        self.assertEqual(hd["tier"], "Tier_1")
        self.assertEqual(hd["subtier"], "Tier_1A")

    def test_tier_1a_1b_2_3_and_excluded(self):
        t1a = classify_setd2_variant("Missense_Mutation", "p.Q1667E", vaf=0.054, purity=10.0, tmb=0.86)
        self.assertEqual(t1a["tier"], "Tier_1")
        self.assertEqual(t1a["subtier"], "Tier_1A")
        self.assertEqual(t1a["domain"], "SET_catalytic")

        t1b = classify_setd2_variant("Frame_Shift_Del", "K1130Vfs*5", vaf=0.063, purity=33.0, tmb=24.07)
        self.assertEqual(t1b["tier"], "Tier_1")
        self.assertEqual(t1b["subtier"], "Tier_1B")

        t2 = classify_setd2_variant("Missense_Mutation", "p.R1625H", vaf=0.05, purity=60.0, tmb=4.0)
        self.assertEqual(t2["tier"], "Tier_2")
        self.assertEqual(t2["subtier"], "Tier_2")

        t3 = classify_setd2_variant("Missense_Mutation", "p.P2026S", vaf=0.073, purity=32.0, tmb=88.5)
        self.assertEqual(t3["tier"], "Tier_3")
        self.assertEqual(t3["subtier"], "Tier_3")

        ex = classify_setd2_variant("Silent", "p.A100A", vaf=0.40, purity=50.0)
        self.assertEqual(ex["tier"], "Excluded")

        best_t, best_st = classify_patient_best_tier([t3, t1b, t2])
        self.assertEqual((best_t, best_st), ("Tier_1", "Tier_1B"))


if __name__ == "__main__":
    unittest.main()
