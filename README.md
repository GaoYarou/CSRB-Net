# CSRB-Net: Structure-Rectified Evidence Reassembly Network

## Project Overview

This repository provides a PyTorch implementation of **CSRB-Net**, a classroom student behavior detection framework designed for dense, occluded, and fine-grained classroom images.

CSRB-Net addresses two common difficulties in classroom behavior detection:

1. **Spatial representation inconsistency** caused by classroom perspective, seating distribution, front–back scale variation, and viewpoint changes.
2. **Incomplete behavioral evidence** caused by occlusion, crowding, pose variation, and the fact that student behaviors are often determined by multiple local cues such as the head, hands, upper limbs, and desk area.

To improve detection robustness, the method combines two modules:

- **Classroom Structure Rectification Module (CSRM)**: rectifies perspective-affected feature representations by using local appearance, global classroom layout, and normalized spatial positions.
- **Behavior Evidence Reassembly Module (BERM)**: adaptively samples and reassembles multiple behavior-sensitive local evidences within each student candidate region.

The code is intended for research reproduction, ablation studies, and further development of classroom image analysis methods.

---

## Repository Structure

```text
csrb_net_code/
├── csrb_net/
│   ├── __init__.py
│   ├── config.py        # Central configuration and default hyperparameters
│   ├── dataset.py       # Dataset loader for YOLO-style classroom behavior annotations
│   ├── losses.py        # Detection loss functions and evaluation utilities
│   ├── model.py         # CSRB-Net detector and region-level feature processing
│   ├── modules.py       # CSRM, BERM, backbone, and feature-processing modules
│   ├── train.py         # Training entry point
│   └── validate.py      # Validation and evaluation entry point
└── README.md
```

If your local repository contains additional scripts, such as inference, visualization, or checkpoint conversion tools, place them under the same project directory and describe their usage in this file.

---

## Dataset Information

### Supported Datasets

The implementation is designed for classroom student behavior detection datasets with image-level object annotations.

The manuscript evaluates CSRB-Net on two classroom behavior detection datasets:

| Dataset | Images | Annotated instances | Behavior classes | Suggested use |
|---|---:|---:|---:|---|
| SCB-Dataset3 | 5,686 | 45,578 | 6 | Dense classroom behavior detection with scale variation and fine-grained behavior similarity |
| STBD-08 | 8,884 | 267,888 | 8 | Large-scene classroom behavior detection with dense targets and long-tailed categories |

### Behavior Categories

For **SCB-Dataset3**, the behavior categories include:

```text
raising_hand
reading
writing
using_phone
looking_down
lying_on_desk
```

For **STBD-08**, the behavior categories include:

```text
writing
reading
listening
turning_head
raising_hand
standing_up
discussing
guiding
```

Please ensure that the class order in your dataset label files is consistent with the `num_classes` setting used during training and validation.

### Expected Data Format

The default dataset loader expects a YOLO-style directory structure:

```text
dataset_root/
├── images/
│   ├── 000001.jpg
│   ├── 000002.jpg
│   └── ...
└── labels/
    ├── 000001.txt
    ├── 000002.txt
    └── ...
```

Each label file should have the same base filename as its corresponding image. Each line in a label file should follow this format:

```text
class_id x_center y_center width height
```

where:

- `class_id` is the integer category index starting from `0`;
- `x_center` and `y_center` are the normalized center coordinates of the bounding box;
- `width` and `height` are the normalized width and height of the bounding box;
- all coordinates should be normalized to the range `[0, 1]`.

Example:

```text
0 0.5123 0.4381 0.0835 0.1724
3 0.2316 0.5278 0.0642 0.1489
```

### Recommended Split Format

The manuscript uses image-level training, validation, and test splits. A recommended directory layout is:

```text
dataset_root/
├── train/
│   ├── images/
│   └── labels/
├── val/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

If your local loader expects a single `images/` and `labels/` directory, keep the simpler structure shown above. If separate train/validation/test directories are used, update the dataset path in `config.py` or pass the corresponding path through the command line.

---

## Code Information

### Main Components

| File | Description |
|---|---|
| `config.py` | Stores default training settings, dataset paths, image size, number of classes, optimizer settings, and module hyperparameters. |
| `dataset.py` | Loads classroom images and YOLO-style annotations, converts normalized boxes into model-ready tensors, and applies basic preprocessing. |
| `modules.py` | Implements the main network modules, including the feature backbone, CSRM, BERM, and feature-fusion operations. |
| `model.py` | Defines the full CSRB-Net detector, including feature extraction, structure rectification, candidate-region processing, and behavior prediction. |
| `losses.py` | Provides classification loss, bounding-box regression loss, confidence loss, and metric-related functions. |
| `train.py` | Runs model training, checkpoint saving, and training-log output. |
| `validate.py` | Loads a trained checkpoint and evaluates the model on a validation or test set. |

### Key Model Modules

#### Classroom Structure Rectification Module

CSRM uses local feature responses, global layout information, and normalized spatial coordinates to predict axis-decomposed spatial offsets. These offsets are used to perform deformable feature resampling, which maps perspective-affected classroom features into a more consistent structural space.

The purpose of CSRM is not only to enhance feature strength, but also to reduce representation shifts caused by classroom layout, seating position, and camera viewpoint.

#### Behavior Evidence Reassembly Module

BERM operates on candidate student regions. Instead of using only one holistic region feature, it dynamically samples multiple behavior-sensitive local evidences and reassembles them with global region semantics. Cross-evidence interaction is then used to organize the relationships among local cues.

This design is useful for behaviors whose visual evidence is dispersed or partially occluded, such as raising a hand, writing, looking down, or turning the head.

---

## Requirements

The code requires Python and PyTorch. The recommended environment is:

```text
Python >= 3.10
PyTorch >= 2.1.0
NumPy
Pillow
```

Recommended hardware:

```text
NVIDIA GPU with CUDA support
GPU memory: 8 GB or higher recommended
System memory: 16 GB or higher recommended
```

The manuscript experiments were conducted with Python 3.10.13 and PyTorch 2.1.0 on an NVIDIA GeForce RTX 4090 GPU. Other CUDA-enabled GPUs can also be used, but batch size and image size may need to be adjusted according to available memory.

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/GaoYarou/CSRB-Net.git
cd CSRB-Net
```

### 2. Create a Python environment

Using Conda:

```bash
conda create -n csrbnet python=3.10 -y
conda activate csrbnet
```

Or using `venv`:

```bash
python -m venv csrbnet_env
source csrbnet_env/bin/activate
```

On Windows, activate the environment with:

```bash
csrbnet_env\Scripts\activate
```

### 3. Install dependencies

```bash
pip install torch numpy pillow
```

If you need a CUDA-specific PyTorch version, install PyTorch according to your CUDA version from the official PyTorch installation guide.

---

## Usage Instructions

### Step 1: Prepare the dataset

Organize your dataset as follows:

```text
/path/to/dataset_root/
├── images/
│   ├── 000001.jpg
│   └── ...
└── labels/
    ├── 000001.txt
    └── ...
```

Check that:

- every image has a corresponding `.txt` annotation file;
- every annotation line follows the YOLO format;
- box coordinates are normalized to `[0, 1]`;
- class indices start from `0`;
- the number of behavior categories matches `--num-classes`.

### Step 2: Train the model

Example for SCB-Dataset3 with six behavior classes:

```bash
python -m csrb_net.train \
  --data /path/to/SCB-Dataset3 \
  --num-classes 6 \
  --epochs 160 \
  --batch-size 8 \
  --output runs/csrb_net_scb.pt
```

Example for STBD-08 with eight behavior classes:

```bash
python -m csrb_net.train \
  --data /path/to/STBD-08 \
  --num-classes 8 \
  --epochs 160 \
  --batch-size 8 \
  --output runs/csrb_net_stbd.pt
```

### Step 3: Validate the model

```bash
python -m csrb_net.validate \
  --data /path/to/dataset_root \
  --checkpoint runs/csrb_net_scb.pt \
  --num-classes 6
```

For STBD-08:

```bash
python -m csrb_net.validate \
  --data /path/to/STBD-08 \
  --checkpoint runs/csrb_net_stbd.pt \
  --num-classes 8
```

### Step 4: Adjust hyperparameters

Common hyperparameters can be modified in `config.py` or through command-line arguments, depending on your local implementation. Important settings include:

```text
image_size
batch_size
epochs
learning_rate
weight_decay
num_classes
roi_align_size
num_local_evidences
csrm_channel_dimension
loss_weights
```

If GPU memory is limited, reduce `batch_size` first. If the model underfits, consider increasing training epochs or adjusting the learning rate schedule.

---

## Methodology

The implementation follows the main pipeline below.

### 1. Image preprocessing

Input classroom images are resized to a fixed resolution and converted into tensors. Bounding-box annotations are loaded from YOLO-style label files and converted into the format required by the detection branch.

### 2. Feature extraction

A backbone network with feature pyramid processing extracts multi-scale classroom image features. These features preserve both semantic information and spatial details required for student behavior localization.

### 3. Classroom structure rectification

CSRM estimates spatial offsets based on local appearance, global classroom context, and normalized coordinates. The feature map is then rectified through differentiable resampling. A gated fusion and residual compensation mechanism is used to preserve fine-grained local details after rectification.

### 4. Candidate-region generation

The detection branch predicts student candidate regions and preliminary behavior-related features. Region-level features are extracted for each candidate student instance.

### 5. Behavior evidence reassembly

BERM dynamically samples multiple local behavior evidences within each candidate region. These evidences are fused with global region semantics and further refined through cross-evidence interaction, producing a complete and discriminative behavior representation.

### 6. Joint optimization

The model is optimized with a joint detection objective consisting of:

```text
classification loss
bounding-box regression loss
object confidence loss
```

The final objective encourages the model to classify student behaviors correctly, localize student regions accurately, and suppress background false positives.

### 7. Evaluation

The recommended evaluation metrics are:

```text
mAP@0.5
F1 score
precision
recall
```

The manuscript reports mAP and F1 as the primary metrics because they jointly reflect localization quality, classification accuracy, false positives, and missed detections in dense classroom scenarios.

---

## Reproducing the Manuscript Experiments

To reproduce the main experiments:

1. Download or prepare SCB-Dataset3 and STBD-08.
2. Convert annotations into YOLO-style label files if necessary.
3. Use the same image-level train, validation, and test splits as reported in the manuscript.
4. Train CSRB-Net for 160 epochs with batch size 8.
5. Evaluate the trained checkpoint on the test set.
6. Report mAP@0.5 and F1 score.

The manuscript uses the following dataset splits:

| Dataset | Training images | Validation images | Test images |
|---|---:|---:|---:|
| SCB-Dataset3 | 4,549 | 568 | 569 |
| STBD-08 | 7,107 | 888 | 889 |

For fair comparison, use the same split and evaluation protocol for all baseline methods.

---

## Expected Results

The manuscript reports the following results:

| Dataset | mAP | F1 |
|---|---:|---:|
| SCB-Dataset3 | 89.47% | 86.92% |
| STBD-08 | 87.18% | 84.63% |

Actual results may vary slightly depending on random seed, GPU type, PyTorch version, dataset split, image preprocessing, and implementation details.

---

## Notes on Reproducibility

- Fix random seeds when comparing different model variants.
- Keep the same dataset split for all methods.
- Use the same IoU threshold when computing mAP and F1.
- Record Python, PyTorch, CUDA, and GPU versions.
- Save checkpoints, logs, and evaluation outputs for later verification.
- When modifying CSRM or BERM, run ablation experiments to verify the contribution of each component.

---

## Citation

If this code or method is used in academic work, please cite the corresponding manuscript:

```bibtex
@article{gao2026csrbnet,
  title   = {Structure-Rectified Evidence Reassembly Network for Occlusion-Robust Student Behavior Detection in Classroom Images},
  author  = {Gao, Yarou and Gao, Wenjun},
  journal = {Manuscript},
  year    = {2026}
}
```

If you use SCB-Dataset3 or STBD-08, please also cite the original dataset papers according to their official citation formats.

---

## Data and Code Availability

The code is publicly available at:

```text
https://github.com/GaoYarou/CSRB-Net.git
```

SCB-Dataset3 can be obtained from:

```text
https://github.com/Whiffe/SCB-dataset
```

Please follow the license and usage terms of each dataset.

---

## License

The license is not specified in this README. Before redistribution or commercial use, please check the repository license file or contact the authors.

---

## Contact

For questions about the manuscript, code, or dataset preparation, please contact the corresponding author listed in the paper.
