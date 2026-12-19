"""Synthetic scenes: coloured rectangles on a dark background.

Ground-truth boxes are known by construction. This is NOT a real
detection dataset; it exists so box geometry / NMS / mAP code can be
exercised end-to-end and verified exactly.
"""
import numpy as np
CLASS_NAMES=["red","green","blue"]
CLASS_COLORS=np.array([[0.9,0.2,0.2],[0.2,0.85,0.25],[0.25,0.35,0.95]])

def make_scene(rng, size=64, n_objects=None):
    """Return (image HxWx3 float, boxes Nx4 xyxy in pixels, labels N)."""
    if n_objects is None: n_objects=int(rng.integers(1,5))
    img=np.full((size,size,3),0.08)+rng.normal(0,0.02,(size,size,3))
    boxes=[]; labels=[]; attempts=0
    while len(boxes)<n_objects and attempts<100:
        attempts+=1
        w=int(rng.integers(10,24)); h=int(rng.integers(10,24))
        x=int(rng.integers(0,size-w)); y=int(rng.integers(0,size-h))
        cand=np.array([x,y,x+w,y+h],dtype=float)
        # keep objects separated so the colour detector is well-posed
        if any(not (cand[2]+2<b[0] or b[2]+2<cand[0] or cand[3]+2<b[1] or b[3]+2<cand[1]) for b in boxes):
            continue
        cls=int(rng.integers(0,3))
        img[y:y+h,x:x+w]=CLASS_COLORS[cls]+rng.normal(0,0.03,(h,w,3))
        boxes.append(cand); labels.append(cls)
    return np.clip(img,0,1), np.array(boxes).reshape(-1,4), np.array(labels,dtype=int)

def make_dataset(n=120, seed=0, size=64):
    rng=np.random.default_rng(seed)
    return [make_scene(rng,size=size) for _ in range(n)]

def connected_components(mask):
    """BFS labelling of a boolean mask; returns list of (y0,x0,y1,x1,area)."""
    h,w=mask.shape; seen=np.zeros_like(mask,bool); comps=[]
    for sy in range(h):
        for sx in range(w):
            if not mask[sy,sx] or seen[sy,sx]: continue
            stack=[(sy,sx)]; seen[sy,sx]=True; pts=[]
            while stack:
                y,x=stack.pop(); pts.append((y,x))
                for dy,dx in ((1,0),(-1,0),(0,1),(0,-1)):
                    ny,nx=y+dy,x+dx
                    if 0<=ny<h and 0<=nx<w and mask[ny,nx] and not seen[ny,nx]:
                        seen[ny,nx]=True; stack.append((ny,nx))
            ys=[p[0] for p in pts]; xs=[p[1] for p in pts]
            comps.append((min(ys),min(xs),max(ys)+1,max(xs)+1,len(pts)))
    return comps

def colour_detector(image, min_area=40):
    """Simple honest detector: nearest class colour + connected components.

    Returns boxes (xyxy), scores, labels. Score = mean colour closeness
    of pixels inside the component, in (0,1]. This is a classical
    baseline, not a learned YOLO network.
    """
    flat=image.reshape(-1,3)
    d=np.linalg.norm(flat[:,None,:]-CLASS_COLORS[None,:,:],axis=2)  # Px3
    nearest=d.argmin(axis=1).reshape(image.shape[:2])
    closeness=np.exp(-d.min(axis=1)).reshape(image.shape[:2])
    boxes=[]; scores=[]; labels=[]
    for cls in range(3):
        mask=(nearest==cls)&(closeness>0.55)
        for (y0,x0,y1,x1,area) in connected_components(mask):
            if area<min_area: continue
            boxes.append([x0,y0,x1,y1]); labels.append(cls)
            scores.append(float(closeness[y0:y1,x0:x1].mean()))
    if not boxes: return np.zeros((0,4)),np.zeros(0),np.zeros(0,dtype=int)
    return np.array(boxes,float),np.array(scores),np.array(labels,int)
