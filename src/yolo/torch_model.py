"""Optional PyTorch YOLO-style head skeleton — NOT RUN in this repo.

Requires torch (not in requirements.txt) plus pretrained backbone
weights and a labelled detection dataset (e.g. COCO/VOC format) to
train meaningfully. Guarded so importing never fails without torch.
"""
try:
    import torch
    import torch.nn as nn
    class YoloHead(nn.Module):
        def __init__(self, in_ch=256, n_anchors=3, n_classes=3):
            super().__init__()
            self.conv=nn.Conv2d(in_ch, n_anchors*(5+n_classes), 1)
            self.n_anchors=n_anchors; self.n_classes=n_classes
        def forward(self,x):
            b,_,h,w=x.shape
            return self.conv(x).view(b,h,w,self.n_anchors,5+self.n_classes)
    TORCH_AVAILABLE=True
except Exception:  # pragma: no cover
    YoloHead=None; TORCH_AVAILABLE=False
