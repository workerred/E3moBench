import os
import unittest
os.environ.setdefault("SECRET_KEY","unit-test-only")
from tools.export_dimension_scores_with_base_info import merge_base_with_score
from tools.build_pair2score_vad_exports import build_pair2score_documents


class ExportTests(unittest.TestCase):
    def test_export_uses_offline_estimates_instead_of_online_rating(self):
        row={"video_filename":"1.mp4","pool_type":"evoked","dimension":"valence","prior_mu":5,
             "mu":8,"sigma":0.1,"offline_mu":6,"offline_sigma":0.6,
             "comparison_count":12,"unique_opponent_count":6,"is_golden":False,"golden_score":None,
             "is_budget_ready":False,"is_full_ready":False,"is_stalled":False,"is_converged":False}
        item=merge_base_with_score({},row)
        self.assertEqual(item['score_mu'],6)
        self.assertEqual(item['score_sigma'],0.6)

    def test_missing_offline_score_is_not_silently_written_as_final_vad(self):
        base={'evoked':[{'sample_id':1,'sample_video_name':'1.mp4'}],'expressed':[]}
        with self.assertRaises(ValueError):
            build_pair2score_documents(base,{'valence':[],'arousal':[],'dominance':[]})


if __name__=='__main__': unittest.main()
