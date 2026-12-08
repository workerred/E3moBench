import os
import unittest
from unittest.mock import patch
os.environ.setdefault('SECRET_KEY','unit-test-only')
from services import nightly_mle_service as nightly


class Cursor:
    def __init__(self,conn): self.conn=conn
    def __enter__(self): return self
    def __exit__(self,*args): pass
    def execute(self,sql,params=()): self.conn.writes.append((sql,params))


class Connection:
    def __init__(self): self.writes=[];self.commits=0;self.rollbacks=0
    def cursor(self): return Cursor(self)
    def commit(self): self.commits+=1
    def rollback(self): self.rollbacks+=1
    def close(self): pass


class NightlyIntegrationTests(unittest.TestCase):
    def run_fit(self,**kwargs):
        conn=Connection()
        items=[{'video_filename':sid,'is_golden':sid=='a','golden_score':5 if sid=='a' else None,
                'prior_mu':5.,'mu':5.,'sigma':0.01,'offline_sigma':1.333,'status':'active'} for sid in 'abc']
        rows=[{'pool_type':'evoked','dimension':'valence','sample_a':'a','sample_b':'b','annotator':'u','result':0,'weight':1.}]*8
        mocks={
            '_get_db_connection':conn,'_ensure_mle_snapshots_table':None,'_ensure_all_known_dimensions_seeded':0,
            '_get_active_dimensions':[{'pool_type':'evoked','dimension':'valence'}],
            '_load_all_comparisons':rows,'_load_dimension_items':items,
            '_get_new_annotation_count_since_last_mle':8,'_get_previous_snapshot':None,
        }
        from contextlib import ExitStack
        with ExitStack() as stack:
            for name,value in mocks.items(): stack.enter_context(patch.object(nightly,name,return_value=value))
            update=stack.enter_context(patch.object(nightly,'_update_batch_items'))
            save=stack.enter_context(patch.object(nightly,'_save_mle_snapshot'))
            result=nightly.run_mle_for_all_dimensions('unused',max_epochs=2,force=True,**kwargs)
        return conn,result,update,save

    def test_wrapper_keeps_unseen_items_and_uses_offline_uncertainty(self):
        conn,result,update,save=self.run_fit()
        self.assertFalse(result['errors'])
        self.assertEqual(result['dimensions_processed'],1)
        run=result['runs'][0]
        self.assertEqual(run['graph']['node_count'],3)
        self.assertIn('c',run['graph']['isolated_samples'])
        self.assertEqual(run['stopping']['candidate_count'],2)
        self.assertFalse(run['stopping']['complete'])
        self.assertEqual(save.call_args.args[5],list('abc'))
        # Online sigma was 0.01; smoothing must start from offline_sigma=1.333.
        self.assertGreater(float(save.call_args.args[4][1]),0.4)

    def test_final_mode_is_recorded_with_weak_prior_settings(self):
        _,result,_,_=self.run_fit(final_mode=True)
        self.assertEqual(result['runs'][0]['mode'],'final_weak_prior')
        self.assertEqual(result['runs'][0]['settings']['prior_l2'],0.15)
        self.assertEqual(result['runs'][0]['settings']['prior_decay'],0.20)

    def test_dry_run_does_not_write_or_commit(self):
        conn,result,update,save=self.run_fit(dry_run=True)
        self.assertEqual(result['dimensions_processed'],1)
        self.assertEqual(conn.commits,0)
        self.assertEqual(conn.writes,[])
        update.assert_not_called()
        save.assert_not_called()


if __name__=='__main__': unittest.main()
