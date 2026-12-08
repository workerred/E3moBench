import json
import os
import uuid
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("SECRET_KEY", "unit-test-only")

import numpy as np
from config import Config
from services.task_allocator import TaskAllocator
from services.nightly_mle_service import NightlyMLEOptimizer
from services.reference_prior_service import ReferencePriorService


def comparison(a="a", b="b", result=0, annotator="rater"):
    return {"sample_a": a, "sample_b": b, "result": result, "annotator": annotator}


class PaperBehaviorTests(unittest.TestCase):
    def test_bridge_uses_minimum_gap_without_high_low_bands(self):
        items = [{"video_filename": "a", "mu": 6.5}, {"video_filename": "b", "mu": 3.5}]
        self.assertIsNotNone(TaskAllocator._bridge_select(items, [], {}))

    def test_bridge_accepts_wide_gap_and_rejects_small_gap(self):
        items = [{"video_filename": "a", "mu": 6.0}, {"video_filename": "b", "mu": 3.1}]
        self.assertIsNone(TaskAllocator._bridge_select(items, [], {}))
        items[0]["mu"] = 8.0
        self.assertIsNotNone(TaskAllocator._bridge_select(items, [], {}))

    def test_degree_six_does_not_imply_connected(self):
        rows = [comparison(a,b) for a,b in [("a","b"),("c","d")] for _ in range(6)]
        self.assertFalse(NightlyMLEOptimizer().check_graph_connectivity(rows, list("abcd"))[1])

    def test_isolated_imported_sample_is_not_connected(self):
        self.assertFalse(NightlyMLEOptimizer().check_graph_connectivity([comparison()], list("abc"))[1])

    def test_max_epochs_does_not_claim_optimizer_converged(self):
        out = NightlyMLEOptimizer(max_epochs=1, device="cpu").optimize([comparison()]*8, ["a","b"], [5.,5.])
        self.assertFalse(out["converged"])

    def test_tie_margin_is_learned_and_anchors_remain_fixed(self):
        out = NightlyMLEOptimizer(max_epochs=120, device="cpu").optimize(
            [comparison(result=1)]*30, ["a","b"], [5.,5.], golden_mask=[True,False])
        self.assertIn("tie_margin", out)
        self.assertGreater(out["tie_margin"], 0.5)
        self.assertEqual(float(out["scores"][0]), 5.)
        self.assertTrue(np.all((out["sigmas"] >= 0.2) | (out["sigmas"] == Config.BURN_IN_GOLDEN_SIGMA)))

    def test_fisher_matches_mixture_gradient_and_adaptive_prior(self):
        opt = NightlyMLEOptimizer()
        # At d=0, p=sigmoid(-0.5), eta=0.5. Eq. (8), before temporal smoothing.
        p = 1 / (1+np.exp(0.5))
        q = 0.5*p + 0.5/3
        g = 0.5*p*(1-p)/q
        expected = 1/np.sqrt(g*g + 2/1.01)
        sigma = opt._extract_fisher_sigmas([comparison()], ["a","b"], [5.,5.])
        self.assertAlmostEqual(float(sigma[0]), expected, places=6)

    def test_compact_anchors_are_fixed_and_candidate_final_vad_is_ignored(self):
        path = Path(__file__).parent / ("fixture_" + uuid.uuid4().hex + ".json")
        try:
            rows = [{"sample_video_name":"1.mp4", "anchor_type":"golden_anchor", "final_VAD":{d:7 for d in Config.DIMENSIONS}},
                    {"sample_video_name":"2.mp4", "anchor_type":"non_anchor", "final_VAD":{d:9 for d in Config.DIMENSIONS}, "reference_vad":{}},
                    {"sample_video_name":"3.mp4", "anchor_type":"non_anchor", "reference_vad":{}}]
            path.write_text(json.dumps(rows), encoding="utf-8")
            with patch.object(Config,"EVOKED_200_INFO_JSON_PATH",str(path)), patch.object(Config,"EVOKED_1500_INFO_JSON_PATH",str(path)):
                items = ReferencePriorService.build_seed_items_for_dimension("evoked","valence")
            self.assertEqual(len(items),3)
            anchors = [x for x in items if x["is_golden"]]
            self.assertEqual(len(anchors),1)
            self.assertEqual(anchors[0]["mu"],7.)
            self.assertEqual(next(x for x in items if x["video_filename"]=="2.mp4")["mu"],5.)
        finally:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
