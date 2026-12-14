"""Small deterministic checks; no images, checkpoints or training required."""
import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src/evaluation')]

class CoreTests(unittest.TestCase):
    def test_slice_geometry(self):
        from predict_ultralytics_original import axis_starts
        self.assertEqual(axis_starts(4000,1280,.2),[0,1024,2048,2720])
        self.assertEqual(axis_starts(1920,1280,.2),[0,640])

    def test_final_projection(self):
        import numpy as np
        from formal_prediction_geometry import project_arrays
        boxes=np.array([[-2,-1,10,11],[110,10,120,20]],dtype=np.float32)
        scores=np.array([.7,.8],dtype=np.float32)
        out,sc=project_arrays(boxes,scores,100,100,np)
        np.testing.assert_array_equal(out,[[0,0,10,11]])
        self.assertAlmostEqual(float(sc[0]),.7,places=6)

    def test_two_fixed_metric_points(self):
        from final_metrics import fixed_metrics
        coco={'info':{},'images':[{'id':i,'width':100,'height':100,'density_group':d}
            for i,d in enumerate(['low_abundance','moderate_abundance','super_abundance'],1)],
            'categories':[{'id':1,'name':'whitefly'}],
            'annotations':[{'id':i,'image_id':i,'category_id':1,'bbox':[10,10,10,10],
                            'area':100,'iscrowd':0} for i in (1,2)]}
        predictions=[{'image_id':i,'category_id':1,'bbox':[10,10,10,10], 'score':s}
                     for i,s in ((1,.8),(2,.6))]
        result,rows,_=fixed_metrics(coco,predictions,.75,3)
        self.assertEqual(result['count_fixed']['count_mae'],0)
        self.assertAlmostEqual(result['count_validation_locked']['count_mae'],1/3)
        self.assertGreater(result['coco']['ap50_95_max1000'],.999)
        self.assertEqual(len(rows),3)
        empty,_,_=fixed_metrics(coco,[],.75,3)
        self.assertAlmostEqual(empty['count_fixed']['count_mae'],2/3)

    def test_semantic_prefix_rejects_mismatch(self):
        import torch
        from goal_compact_transfer import semantic_prefix_transfer
        target={'model.0.conv.weight':torch.zeros(2,3),'model.23.weight':torch.zeros(2,2)}
        source={'model.0.conv.weight':torch.ones(2,3),'model.23.weight':torch.ones(2,2)}
        got=semantic_prefix_transfer(source,target)
        self.assertEqual(list(got),['model.0.conv.weight'])
        with self.assertRaises(ValueError):semantic_prefix_transfer({},target)

if __name__=='__main__':unittest.main()
