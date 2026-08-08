# Paper Notes

## Table 1: Clean Baseline Comparison

Table 1 compares zero-shot SAM and HQ-SAM with identical ViT-H backbones and clean ground-truth box prompts on the 1,449-image validation split. We report instance-averaged mIoU, Boundary IoU, and Boundary F-score.

## Table 2: Bounding-Box Noise Robustness

Table 2 evaluates robustness to realistic prompt localization errors by perturbing each side of the ground-truth box by uniformly sampled offsets at 10% and 20% of the box dimensions. The same seed and noisy boxes are used for both models.

## Figure 1: Qualitative Hard Cases

Figure 1 presents representative cases selected for low SAM Boundary IoU and substantial HQ-SAM improvement. Each case shows the original image, ground-truth boundary, both predicted boundaries, and a color-coded boundary error comparison.
