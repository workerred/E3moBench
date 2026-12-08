import base64
import os
import unittest
from unittest.mock import patch
os.environ.setdefault("SECRET_KEY","unit-test-only")

import numpy as np
from app import create_app
from config import Config
from services.bpa_optimizer import NightlyMLEOptimizer, candidate_convergence, resolve_prior_settings
from services.comparison_graph import analyze_graph
from services.task_allocator import TaskAllocator
from services.annotation_service import AnnotationService


class MemoryAnnotationService:
    """Database boundary fixture: real Flask routing/templates, deterministic service responses."""
    next_state = "assigned"

    def start_session(self,data):
        return {**data,"annotator_pk":1,"emotion_track":"elicitation","total_videos":3,"annotator_total_annotations":0}

    def get_next_pair(self,state):
        return {"state":self.next_state,"task_id":7,"video1":"1.mp4","video2":"2.mp4",
                "video1_url":"/videos/elicitation/1.mp4","video2_url":"/videos/elicitation/2.mp4",
                "avg_sigma":0.7,"last_offline_run":{"secret":"hidden"},"is_complete":self.next_state=="complete"}

    def submit_result(self,state,data,manager):
        return {"task_id":data["task_id"],"new_ratings":{"video1":{"mu":7}},"annotator_total_annotations":1}

    def get_stats(self,state):
        return {"total_videos":3,"total_comparisons":10,"full_complete":False,"avg_sigma":0.7}

    def get_mu_ranking(self,**selected):
        return [{"mu":7,"offline_mu":6.5}]

    def get_annotator_stats(self,**selected):
        return {"rater":{"eta":0.9}}


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.service=MemoryAnnotationService()
        self.app=create_app(annotation_service=self.service,trueskill_mgr=object(),testing=True)
        self.client=self.app.test_client()

    def start(self):
        return self.client.post('/api/start_session',json={"annotator_id":"rater","pool_type":"evoked","dimension":"valence"})

    def test_website_routes_and_session(self):
        self.assertEqual(self.client.get('/').status_code,200)
        self.assertEqual(self.client.get('/comparison').status_code,403)
        self.assertEqual(self.start().status_code,200)
        page=self.client.get('/comparison')
        self.assertEqual(page.status_code,200)
        self.assertIn(b'Video A',page.data)
        self.assertNotIn(b'ranking-panel',page.data)
        response=self.client.get('/static/js/comparison.js')
        self.assertEqual(response.status_code,200)
        response.close()

    def test_normal_annotations_do_not_receive_scores_or_reliability(self):
        self.start()
        data=self.client.get('/api/get_next_pair').get_json()
        self.assertNotIn('avg_sigma',data)
        self.assertNotIn('last_offline_run',data)
        data=self.client.post('/api/submit_comparison',json={"task_id":7,"result":"draw"}).get_json()
        self.assertNotIn('new_ratings',data)
        self.assertEqual(data['annotator_total_annotations'],1)

    def test_management_requires_separate_authentication(self):
        self.start()
        self.assertEqual(self.client.get('/api/get_mu_ranking').status_code,401)
        with patch.object(Config,'ADMIN_PASSWORD','test-admin'):
            headers={'Authorization':'Basic '+base64.b64encode(b'admin:test-admin').decode()}
            self.assertEqual(self.client.get('/admin',headers=headers).status_code,200)
            response=self.client.get('/api/admin/report?pool_type=evoked&dimension=valence',headers=headers)
            self.assertEqual(response.status_code,200)
            self.assertEqual(response.get_json()['stats']['avg_sigma'],0.7)

    def test_blocked_is_not_reported_as_completed(self):
        self.start()
        self.service.next_state='blocked'
        data=self.client.get('/api/get_next_pair').get_json()
        self.assertEqual(data['state'],'blocked')
        self.assertFalse(data['is_complete'])

    def test_real_service_handles_blocked_without_assuming_a_pair(self):
        class Repository:
            def allocate_task(self,*args): return {"state":"blocked","message":"Inspect coverage"}
        service=AnnotationService(database=object(),repository=Repository())
        self.assertEqual(service.get_next_pair({'pool_type':'evoked','dimension':'valence','annotator_pk':1})['state'],'blocked')

    def test_anchor_sigma_does_not_bias_global_stopping(self):
        result=candidate_convergence([0.0001,0.0001,0.6],[True,True,False])
        self.assertFalse(result['complete'])
        self.assertEqual(result['mean_candidate_sigma'],0.6)
        self.assertFalse(candidate_convergence([0.4],[False])['complete'])

    def test_uncompared_items_retain_initial_uncertainty(self):
        row={'sample_a':'a','sample_b':'b','annotator':'u','result':0}
        out=NightlyMLEOptimizer(max_epochs=2,device='cpu').optimize([row],['a','b','c'],[5.,5.,5.])
        self.assertEqual(out['sigmas'][2],Config.TRUESKILL_SIGMA)

    def test_smoothing_uses_previous_offline_sigma_and_floor(self):
        row={'sample_a':'a','sample_b':'b','annotator':'u','result':0}
        opt=NightlyMLEOptimizer(max_epochs=2,smoothing=0.,device='cpu')
        out=opt.optimize([row],['a','b'],[5.,5.],previous_sigmas=[0.1,0.5])
        np.testing.assert_allclose(out['sigmas'],[0.2,0.5])

    def test_final_mode_and_explicit_overrides_remain_supported(self):
        self.assertEqual(resolve_prior_settings(),(1.,0.01))
        self.assertEqual(resolve_prior_settings(True),(0.15,0.20))
        self.assertEqual(resolve_prior_settings(True,0.12,0.25),(0.12,0.25))

    def test_burn_in_does_not_connect_the_graph(self):
        rows=[{'sample_a':'a','sample_b':'b','is_burn_in':True}]
        result=analyze_graph(rows,['a','b','c'],['a'])
        self.assertEqual(result['component_count'],3)
        self.assertEqual(result['candidates_without_anchor_path'],['b','c'])

    def test_bridge_prioritizes_components_and_respects_repetition_cap(self):
        items=[{'video_filename':'a','mu':8},{'video_filename':'b','mu':5},{'video_filename':'c','mu':2}]
        history=[{'video1':'a','video2':'b','result':'video1_greater'}]
        pair=TaskAllocator._bridge_select(items,history,{frozenset(('a','c')):20})
        self.assertEqual(set(pair),{'b','c'})

    def test_bridge_recognizes_paths_through_omitted_anchors(self):
        items=[{'video_filename':'a','mu':8},{'video_filename':'b','mu':5},{'video_filename':'c','mu':2}]
        history=[{'video1':'a','video2':'anchor','result':'video1_greater'},
                 {'video1':'anchor','video2':'b','result':'video1_greater'}]
        with patch('services.task_allocator.random.choice',side_effect=lambda choices:choices[0]):
            pair=TaskAllocator._bridge_select(items,history,{frozenset(('a','c')):20})
        self.assertEqual(set(pair),{'b','c'})


if __name__=='__main__': unittest.main()
