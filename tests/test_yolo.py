import sys, pathlib, unittest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/"src"))
import numpy as np
from yolo.boxes import box_iou, non_max_suppression, encode_target, decode_predictions, mean_average_precision
from yolo.data import make_scene, colour_detector

class TestBoxes(unittest.TestCase):
    def test_iou_identical_and_disjoint(self):
        a=np.array([[0,0,10,10]],float)
        self.assertAlmostEqual(box_iou(a,a)[0,0],1.0)
        self.assertAlmostEqual(box_iou(a,np.array([[20,20,30,30]],float))[0,0],0.0)
        self.assertAlmostEqual(box_iou(a,np.array([[5,0,15,10]],float))[0,0],50/150,places=6)
    def test_nms_suppresses_duplicate_keeps_other_class(self):
        boxes=np.array([[0,0,10,10],[1,1,11,11],[0,0,10,10]],float)
        keep=non_max_suppression(boxes,np.array([0.9,0.8,0.7]),np.array([0,0,1]))
        self.assertEqual(sorted(keep.tolist()),[0,2])
    def test_encode_decode_roundtrip(self):
        gt=np.array([[8,8,24,24],[40,40,56,52]],float); gl=np.array([0,2])
        target,assign=encode_target(gt,gl); self.assertEqual(len(assign),2)
        db,ds,dl=decode_predictions(target)
        keep=non_max_suppression(db,ds,dl,score_thresh=0.5)
        self.assertEqual(len(keep),2)
        self.assertGreater(box_iou(db[keep],gt).max(axis=1).min(),0.95)
    def test_map_perfect_and_empty(self):
        gt=[np.array([[0,0,10,10]],float)]; gl=[np.array([1])]
        m,_=mean_average_precision(gt,[np.array([0.9])],gl,gt,gl)
        self.assertAlmostEqual(m,1.0,places=6)
        m2,_=mean_average_precision([np.zeros((0,4))],[np.zeros(0)],[np.zeros(0,int)],gt,gl)
        self.assertEqual(m2,0.0)
    def test_detector_finds_synthetic_objects(self):
        rng=np.random.default_rng(3); img,gt,gl=make_scene(rng,n_objects=3)
        boxes,scores,labels=colour_detector(img)
        self.assertEqual(len(boxes),len(gt))
if __name__=="__main__": unittest.main()
