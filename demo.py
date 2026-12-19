"""Demo: synthetic scenes -> colour detector + jittered duplicates ->
NMS -> mAP. Also verifies encode->decode round-trip of GT boxes.
Writes results.json. Run: python demo.py"""
import json, sys, pathlib
sys.path.insert(0,str(pathlib.Path(__file__).parent/"src"))
import numpy as np
from yolo.data import make_dataset, colour_detector, CLASS_NAMES
from yolo.boxes import (non_max_suppression, mean_average_precision,
                        encode_target, decode_predictions, box_iou)

def main(n=120, seed=7):
    data=make_dataset(n=n, seed=seed)
    rng=np.random.default_rng(0)
    raw_preds=[]; preds_b=[]; preds_s=[]; preds_l=[]; gts_b=[]; gts_l=[]
    total_raw=0; total_kept=0
    for img,gt,gl in data:
        boxes,scores,labels=colour_detector(img)
        # simulate a dense detector emitting jittered duplicates
        if len(boxes):
            dup=boxes+rng.normal(0,1.5,boxes.shape)
            boxes=np.vstack([boxes,dup]); scores=np.concatenate([scores,scores*0.9])
            labels=np.concatenate([labels,labels])
        total_raw+=len(boxes)
        keep=non_max_suppression(boxes,scores,labels,iou_thresh=0.5)
        total_kept+=len(keep)
        preds_b.append(boxes[keep]); preds_s.append(scores[keep]); preds_l.append(labels[keep])
        gts_b.append(gt); gts_l.append(gl)
    map50,aps=mean_average_precision(preds_b,preds_s,preds_l,gts_b,gts_l,iou_thresh=0.5)
    map75,_=mean_average_precision(preds_b,preds_s,preds_l,gts_b,gts_l,iou_thresh=0.75)
    # encode -> decode round trip on GT
    ious=[]
    for img,gt,gl in data[:30]:
        target,assign=encode_target(gt,gl)
        db,ds,dl=decode_predictions(target)
        keep=non_max_suppression(db,ds,dl,iou_thresh=0.5,score_thresh=0.5)
        if len(keep) and len(gt):
            ious.extend(box_iou(db[keep],gt).max(axis=1).tolist())
    results={"dataset":"synthetic coloured rectangles, 64x64, 3 classes (not real imagery)",
             "n_images":n,"classes":CLASS_NAMES,
             "detector":"classical colour-threshold + connected components (not learned)",
             "detections_before_nms":int(total_raw),"detections_after_nms":int(total_kept),
             "mAP@0.5":round(map50,4),"mAP@0.75":round(map75,4),
             "AP_per_class@0.5":{CLASS_NAMES[i]:round(float(aps[i]),4) for i in range(3)},
             "encode_decode_roundtrip_mean_best_iou":round(float(np.mean(ious)),4) if ious else None}
    pathlib.Path("results.json").write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))
    return results
if __name__=="__main__": main()
