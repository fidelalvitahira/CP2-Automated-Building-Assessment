# CP2 Automated Building Assessment using Computer Vision | Fidela Alvitahira (23135742) | Sunway University
"""Automated Building Assessment: photograph -> defect segmentation -> severity -> 0-7 rating -> Building Condition Index.

The notebook CP2_Automated_Building_Assessment_Fidela_23135742.ipynb runs the pipeline step by step; the code it
calls lives in this package, one module per stage, so that it can be unit-tested and reused.

Modules
-------
config      settings of the final model, constants, device and output folders (the ``Context`` object)
io_utils    reading/writing images, unpacking archives, downloading the SAM checkpoint, portable paths
data        finding and indexing CRACK500, CODEBRIM, SDNET2018 and the Wall Crack dataset; leakage-safe splits
sam_labels  pixel masks for CODEBRIM from its bounding boxes, using SAM
datasets    augmentation, image cache, Dataset class, data loaders and balanced sampling
training    U-Net / U-Net++, loss, training loop, prediction with the tuned crack threshold, evaluation
metrics     IoU / Dice / precision / recall, bootstrap confidence intervals, paired bootstrap, crack F1, kappa
severity    post-processing, crack width/length, area ratios, rating thresholds, 0-7 ratings and the BCI
analysis    evaluation protocol: SDNET2018, monotonicity, weight sensitivity, case studies, timing, human study
viz         overlays and figures
"""
__version__ = '3.0.0'
