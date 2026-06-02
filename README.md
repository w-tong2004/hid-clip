# HiD-CLIP

HiD-CLIP is a research codebase for CLIP-based anomaly detection. This repository contains the core HiD-CLIP implementation, model modules, training entry point, and evaluation entry point.

The public repository intentionally contains code and lightweight configuration only. Datasets, dataset index files, pretrained weights, checkpoints, experiment logs, result images, packaged outputs, and run records are excluded from version control.

## Repository Structure

```text
.
├── dataset/                 # Dataset loader constants and helpers
├── model/                   # CLIP model code and HiD-CLIP modules
├── train.py                 # Training entry point
├── test.py                  # Evaluation entry point
├── evaluate_with_pro.py     # Evaluation with PRO metrics
├── forward_utils.py         # Forward-pass and feature utilities
├── pixel_refine.py          # Pixel-level refinement utilities
└── requirements.txt         # Python dependencies
```

## Installation

```bash
git clone git@github.com:w-tong2004/hid-clip.git
cd hid-clip
conda create -n hidclip python=3.10 -y
conda activate hidclip
pip install -r requirements.txt
```

## Data and Weights

Datasets are not included in this repository. Put local datasets under `./data/` or update dataset root paths in `dataset/constants.py`.

Dataset metadata files are also not included. Prepare local jsonl files for your datasets before training or evaluation. A metadata row should follow this format:

```json
{"image_path": "path/to/image.png", "label": 1.0, "class_name": "class", "mask_path": "path/to/mask.png"}
```

Pretrained CLIP weights and trained checkpoints are excluded. Place required weights in local paths such as `model/` or `ckpt/` according to the command being used.

## Training

```bash
python train.py --shot <shot> --save_path <save_path>
```

Adjust dataset paths, shot settings, checkpoint paths, and GPU settings for the current machine before running training.

## Evaluation

```bash
python test.py --save_path <checkpoint_or_run_path> --dataset <dataset_name>
python evaluate_with_pro.py --help
```

## Version-Control Policy

The repository ignores local data and generated artifacts, including:

- raw datasets and dataset metadata files
- pretrained weights and trained checkpoints
- experiment logs, run records, result images, and packaged outputs
- Python caches and temporary files

Keep large, private, or experiment-specific artifacts on the server or external storage, not in Git.

## Acknowledgement

This work builds on CLIP and OpenCLIP components for CLIP-based anomaly detection research.

## License

See `LICENSE` for license information.
