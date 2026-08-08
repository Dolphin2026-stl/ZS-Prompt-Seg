# ZS-Prompt-Seg

Zero-shot promptable segmentation with SAM and HQ-SAM, with a focus on boundary quality and robustness to imperfect bounding-box prompts.

## Overview

This repository provides a unified evaluation pipeline for comparing Segment Anything (SAM) and HQ-SAM without training or fine-tuning. Both models use ViT-H backbones and receive the same instance-level box prompts on the PASCAL VOC 2012 segmentation validation split. In addition to region overlap, the evaluation measures boundary quality and studies how predictions degrade when the prompt box is perturbed.

The main research question is whether a model designed for higher-quality masks is also more robust when its box prompt is inaccurate. The results show comparable clean-box performance and a clearer HQ-SAM advantage under severe box perturbation, rather than a universal advantage in every boundary metric.

## Method

The evaluation pipeline is:

```text
Image + bounding-box prompt
            |
            v
       SAM / HQ-SAM
            |
            v
      Predicted mask
            |
            v
 mIoU / Boundary IoU / Boundary F-score
```

- **Dataset:** PASCAL VOC 2012 segmentation validation split, containing 1,449 images and 3,403 instances.
- **Models:** SAM ViT-H and HQ-SAM ViT-H with their official pretrained checkpoints.
- **Prompt setting:** one ground-truth bounding box per instance for the clean baseline; independently perturbed box sides for the robustness experiment.
- **Training:** none. All experiments are zero-shot, with no fine-tuning.
- **Metrics:** instance-averaged binary IoU, Boundary IoU, and Boundary F-score. Boundary metrics use a five-pixel tolerance.
- **Noise protocol:** each box side is shifted independently by a uniform offset bounded by 10% or 20% of the box width or height. The random seed is fixed to 42 and the same noisy boxes are used for both models.

Ground-truth segmentation masks are used only for offline evaluation and are never supplied to either model.

## Results

### Clean box prompts

| Model | mIoU | Boundary IoU | Boundary F-score |
|---|---:|---:|---:|
| SAM ViT-H | 0.7724 | **0.6555** | **0.9030** |
| HQ-SAM ViT-H | **0.7737** | 0.6465 | 0.8996 |

Clean-box performance is comparable. HQ-SAM has slightly higher region IoU, while SAM has slightly higher boundary scores.

### Box-noise robustness

| Noise level | Model | mIoU | Boundary IoU | Boundary F-score |
|---:|---|---:|---:|---:|
| 10% | SAM | 0.7356 | **0.6198** | 0.8582 |
| 10% | HQ-SAM | **0.7471** | 0.6170 | **0.8632** |
| 20% | SAM | 0.6272 | 0.5285 | 0.7496 |
| 20% | HQ-SAM | **0.6579** | **0.5346** | **0.7647** |

At 10% noise, HQ-SAM improves mIoU and Boundary F-score but not Boundary IoU. At 20% noise, it leads on all three metrics, indicating a stronger advantage under severe prompt uncertainty.

## Installation

Python 3.10 and a CUDA-capable GPU are recommended. The supplied dependency file targets CUDA 11.8:

```bash
conda create -n zs-prompt-seg python=3.10
conda activate zs-prompt-seg
pip install -r requirements.txt
```

Clone the official HQ-SAM implementation at the relative path expected by the default configuration:

```bash
git clone https://github.com/SysCV/sam-hq.git third_party/sam-hq
```

The full ViT-H evaluation requires approximately 8 GB of GPU memory. CPU execution is supported by the loader but is substantially slower.

## Dataset Preparation

Download the official PASCAL VOC 2012 development kit from the dataset provider and arrange it as follows:

```text
data/
└── VOCdevkit/
    └── VOC2012/
        ├── JPEGImages/
        ├── Annotations/
        ├── ImageSets/Segmentation/val.txt
        └── SegmentationObject/
```

Convert the segmentation validation split to COCO instance format and validate a sample:

```bash
python scripts/convert_voc_to_coco.py
python scripts/prepare_dataset.py --config configs/default.yaml
```

The converter creates `data/voc_2012_val.json`. Dataset files and generated annotations are intentionally excluded from version control.

## Model Preparation

Download the official checkpoints yourself; this repository does not redistribute model weights.

```text
checkpoints/
├── sam_vit_h_4b8939.pth
└── sam_hq_vit_h.pth
```

- SAM checkpoint: obtain `sam_vit_h_4b8939.pth` from the official Segment Anything release.
- HQ-SAM checkpoint: obtain `sam_hq_vit_h.pth` from the official HQ-SAM release.

The relative checkpoint and source paths are configured in `configs/default.yaml`.

## Reproduce

Run the clean SAM baseline and compute its metrics:

```bash
python scripts/evaluate_sam.py --config configs/default.yaml
python scripts/evaluate_metrics.py --boundary-width 5
```

Run the clean HQ-SAM baseline. Its entry point performs inference and writes metrics using the same evaluation implementation:

```bash
python scripts/evaluate_hq_sam.py --config configs/default.yaml
```

Run the shared box-noise robustness experiment:

```bash
python scripts/evaluate_box_noise.py --config configs/default.yaml --seed 42 --noise-levels 0.10 0.20
```

Generate the hard-case analysis and final summary tables from saved results:

```bash
python scripts/analyze_hard_cases.py --config configs/default.yaml
python scripts/summarize_results.py --config configs/default.yaml
```

Generated masks and checkpoints are ignored by Git. Compact metric tables, paper figures, source code, and the compiled paper can be published.

## Repository Layout

```text
configs/    Experiment configuration
src/        Dataset, model adapter, prediction, metric, and visualization modules
scripts/    Data preparation, inference, evaluation, analysis, and summary entry points
outputs/    Generated metrics, figures, and local prediction artifacts
paper/      NeurIPS manuscript, tables, figures, and PDFs
```

## Citation

If this evaluation is useful in your research, cite the accompanying technical report:

```bibtex
@article{anonymous2026boundaryrobustness,
  title   = {Beyond Accurate Prompts: Evaluating Boundary Robustness of Zero-shot Promptable Segmentation Models under Imperfect Box Prompts},
  author  = {Anonymous Authors},
  year    = {2026}
}
```

Author and venue metadata should be updated after the double-blind review period.
