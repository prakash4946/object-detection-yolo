"""YOLO-style box geometry implemented from scratch (numpy only)."""
import numpy as np

def xyxy_to_cxcywh(boxes):
    boxes=np.asarray(boxes,float); cx=(boxes[:,0]+boxes[:,2])/2; cy=(boxes[:,1]+boxes[:,3])/2
    return np.stack([cx,cy,boxes[:,2]-boxes[:,0],boxes[:,3]-boxes[:,1]],axis=1)

def cxcywh_to_xyxy(boxes):
    boxes=np.asarray(boxes,float)
    return np.stack([boxes[:,0]-boxes[:,2]/2,boxes[:,1]-boxes[:,3]/2,
                     boxes[:,0]+boxes[:,2]/2,boxes[:,1]+boxes[:,3]/2],axis=1)

def box_iou(a,b):
    """Pairwise IoU: a (N,4), b (M,4) xyxy -> (N,M)."""
    a=np.asarray(a,float).reshape(-1,4); b=np.asarray(b,float).reshape(-1,4)
    if len(a)==0 or len(b)==0: return np.zeros((len(a),len(b)))
    tl=np.maximum(a[:,None,:2],b[None,:,:2]); br=np.minimum(a[:,None,2:],b[None,:,2:])
    wh=np.clip(br-tl,0,None); inter=wh[:,:,0]*wh[:,:,1]
    area_a=(a[:,2]-a[:,0])*(a[:,3]-a[:,1]); area_b=(b[:,2]-b[:,0])*(b[:,3]-b[:,1])
    union=area_a[:,None]+area_b[None,:]-inter
    return np.where(union>0,inter/np.maximum(union,1e-9),0.0)

def decode_predictions(raw, grid=8, anchors=((16,16),(24,12),(12,24)), image_size=64):
    """Decode a YOLO-style tensor.

    raw: (grid, grid, n_anchors, 5+n_classes) with tx,ty,tw,th,obj,cls...
    Centre = (sigmoid(t)+cell)/grid*image_size; size = anchor*exp(t).
    Returns boxes xyxy, scores (obj*best class), labels.
    """
    raw=np.asarray(raw,float); A=len(anchors); anchors=np.array(anchors,float)
    sig=lambda x:1/(1+np.exp(-x))
    boxes=[]; scores=[]; labels=[]
    for gy in range(grid):
        for gx in range(grid):
            for a in range(A):
                v=raw[gy,gx,a]; obj=sig(v[4])
                cls_probs=sig(v[5:]); cls=int(cls_probs.argmax())
                cx=(sig(v[0])+gx)/grid*image_size; cy=(sig(v[1])+gy)/grid*image_size
                w=anchors[a,0]*np.exp(np.clip(v[2],-3,3)); h=anchors[a,1]*np.exp(np.clip(v[3],-3,3))
                boxes.append([cx-w/2,cy-h/2,cx+w/2,cy+h/2])
                scores.append(obj*cls_probs[cls]); labels.append(cls)
    return np.array(boxes),np.array(scores),np.array(labels)

def encode_target(boxes, labels, grid=8, anchors=((16,16),(24,12),(12,24)), image_size=64, n_classes=3):
    """Assign each GT box to its centre cell + best-IoU anchor (YOLO matching).

    Returns target tensor like decode input and list of assignments
    (gy,gx,anchor,label,anchor_iou). Collisions keep the first box and
    are reported via the returned assignment count vs len(boxes).
    """
    A=len(anchors); target=np.zeros((grid,grid,A,5+n_classes)); target[...,4]=-10
    assignments=[]
    for box,label in zip(boxes,labels):
        cx,cy,w,h=xyxy_to_cxcywh(box[None])[0]
        gx=min(grid-1,int(cx/image_size*grid)); gy=min(grid-1,int(cy/image_size*grid))
        # anchor IoU with centres aligned (shape-only matching, as in YOLOv2)
        anchor_boxes=np.array([[0,0,aw,ah] for aw,ah in anchors],float)
        ious=box_iou(np.array([[0,0,w,h]],float),anchor_boxes)[0]
        a=int(ious.argmax())
        if target[gy,gx,a,4]>-5: continue  # collision: cell/anchor taken
        cell=image_size/grid
        frac_x=cx/cell-gx; frac_y=cy/cell-gy
        eps=1e-4; frac_x=np.clip(frac_x,eps,1-eps); frac_y=np.clip(frac_y,eps,1-eps)
        target[gy,gx,a,0]=np.log(frac_x/(1-frac_x)); target[gy,gx,a,1]=np.log(frac_y/(1-frac_y))
        target[gy,gx,a,2]=np.log(w/anchors[a][0]); target[gy,gx,a,3]=np.log(h/anchors[a][1])
        target[gy,gx,a,4]=10; target[gy,gx,a,5+label]=10
        assignments.append((gy,gx,a,int(label),float(ious[a])))
    return target,assignments

def non_max_suppression(boxes, scores, labels, iou_thresh=0.5, score_thresh=0.05):
    """Class-aware NMS. Returns kept indices sorted by descending score."""
    boxes=np.asarray(boxes,float); scores=np.asarray(scores,float); labels=np.asarray(labels)
    order=np.argsort(-scores); keep=[]
    order=[i for i in order if scores[i]>=score_thresh]
    while order:
        i=order.pop(0); keep.append(i)
        if not order: break
        ious=box_iou(boxes[i:i+1],boxes[order])[0]
        order=[j for j,iou in zip(order,ious) if not (labels[j]==labels[i] and iou>iou_thresh)]
    return np.array(keep,dtype=int)

def average_precision(pred_boxes, pred_scores, pred_labels, gt_boxes_list, gt_labels_list,
                      cls, iou_thresh=0.5):
    """All-point interpolated AP for one class over a dataset.

    pred_* are per-image lists. Greedy matching in score order.
    """
    dets=[]
    n_gt=0
    for img_idx,(pb,ps,pl) in enumerate(zip(pred_boxes,pred_scores,pred_labels)):
        n_gt+=int(np.sum(np.asarray(gt_labels_list[img_idx])==cls))
        for b,s,l in zip(pb,ps,pl):
            if l==cls: dets.append((float(s),img_idx,np.asarray(b,float)))
    if n_gt==0: return float("nan")
    if not dets: return 0.0
    dets.sort(key=lambda t:-t[0])
    matched=[np.zeros(len(g),bool) for g in gt_boxes_list]
    tp=np.zeros(len(dets)); fp=np.zeros(len(dets))
    for i,(s,img_idx,b) in enumerate(dets):
        gt=np.asarray(gt_boxes_list[img_idx],float).reshape(-1,4)
        gl=np.asarray(gt_labels_list[img_idx])
        cand=[j for j in range(len(gt)) if gl[j]==cls and not matched[img_idx][j]]
        if cand:
            ious=box_iou(b[None],gt[cand])[0]; best=int(ious.argmax())
            if ious[best]>=iou_thresh:
                tp[i]=1; matched[img_idx][cand[best]]=True; continue
        fp[i]=1
    tp_c=np.cumsum(tp); fp_c=np.cumsum(fp)
    recall=tp_c/n_gt; precision=tp_c/np.maximum(tp_c+fp_c,1e-9)
    # all-point interpolation: precision envelope from the right
    mprec=np.concatenate([[0],precision,[0]]); mrec=np.concatenate([[0],recall,[1]])
    for i in range(len(mprec)-2,-1,-1): mprec[i]=max(mprec[i],mprec[i+1])
    idx=np.where(mrec[1:]!=mrec[:-1])[0]
    return float(np.sum((mrec[idx+1]-mrec[idx])*mprec[idx+1]))

def mean_average_precision(pred_boxes,pred_scores,pred_labels,gt_boxes_list,gt_labels_list,
                           n_classes=3,iou_thresh=0.5):
    aps=[average_precision(pred_boxes,pred_scores,pred_labels,gt_boxes_list,gt_labels_list,c,iou_thresh)
         for c in range(n_classes)]
    valid=[a for a in aps if not np.isnan(a)]
    return float(np.mean(valid)) if valid else 0.0, aps
