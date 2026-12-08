import os
import unittest
from contextlib import contextmanager
from unittest.mock import Mock,patch
os.environ.setdefault('SECRET_KEY','unit-test-only')
from repositories.annotation_repo import AnnotationRepository


class Database:
    def __init__(self):
        self.cursor=Mock()
        self.cursor.fetchone.return_value=(True,)
    @contextmanager
    def transaction(self): yield None,self.cursor


class TaskLifecycleTests(unittest.TestCase):
    def test_completed_pool_does_not_reassign_an_old_pending_task(self):
        repo=AnnotationRepository(Database())
        with patch.object(repo,'expire_stale_tasks'), patch.object(repo,'_get_annotator_by_id',return_value={'status':'active','total_annotations':1}), \
             patch.object(repo,'count_burn_in_tasks',return_value=5), patch.object(repo,'get_pending_task',return_value={'task_id':9}), \
             patch.object(repo,'get_dimension_stats',return_value={'full_complete':True}), \
             patch.object(repo,'get_allocation_state',return_value={'state':'complete'}),patch.object(repo,'get_annotator_pool_progress',return_value={}):
            self.assertEqual(repo.allocate_task('evoked','valence',1,object())['state'],'complete')

    def test_pending_submission_after_offline_completion_does_not_add_a_comparison(self):
        repo=AnnotationRepository(Database())
        task={'status':'pending','pool_type':'evoked','dimension':'valence','is_burn_in':False,'video1':'a','video2':'b'}
        items=[{'video_filename':s,'mu':5,'sigma':0.3,'status':'completed'} for s in 'ab']
        with patch.object(repo,'expire_stale_tasks'),patch.object(repo,'get_task_for_submit',return_value=task), \
             patch.object(repo,'lock_items_for_task',return_value=items),patch.object(repo,'insert_result') as insert:
            result=repo.submit_task_result('evoked','valence',1,9,'draw',object())
            self.assertEqual(result['state'],'complete')
            insert.assert_not_called()

    def test_task_from_another_subtask_is_rejected(self):
        repo=AnnotationRepository(Database())
        task={'status':'pending','pool_type':'expressed','dimension':'arousal','is_burn_in':False,'video1':'a','video2':'b'}
        with patch.object(repo,'expire_stale_tasks'),patch.object(repo,'get_task_for_submit',return_value=task):
            with self.assertRaisesRegex(ValueError,'subtask'):
                repo.submit_task_result('evoked','valence',1,9,'draw',object())


if __name__=='__main__': unittest.main()
