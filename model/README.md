# CRNN Model for Vietnamese Text Recognition

This directory contains scripts for training, testing, and deploying a CRNN (Convolutional Recurrent Neural Network) model for Vietnamese text recognition.

**Based on:** [deep-text-recognition-benchmark](https://github.com/clovaai/deep-text-recognition-benchmark)  
The model architecture, training, and testing implementations are adapted from the deep-text-recognition-benchmark repository, which provides state-of-the-art text recognition methods.

---

## Table of Contents

1. [Setup](#setup)
2. [Training](#training)
3. [Testing & Prediction](#testing--prediction)
4. [Web Application](#web-application)
5. [Visualization](#visualization)

---

## Setup

### Clone or Reference External Repository

This project uses the **deep-text-recognition-benchmark** repository for model architecture and training/testing implementations.

**Repository:** https://github.com/clovaai/deep-text-recognition-benchmark

**Option 1 - Use existing code (recommended):**

The core files (`model.py`, `train.py`, `test.py`, `dataset.py`, `utils.py`, and `modules/`) are adapted from the benchmark repository and already included in this directory.

**Option 2 - Clone the original repository:**

```bash
# Clone the benchmark repository for reference or updates
git clone https://github.com/clovaai/deep-text-recognition-benchmark.git
```

### CRAFT Text Detection

For text detection in the web application, we use **CRAFT (Character Region Awareness for Text Detection)**.

**Repository:** https://github.com/nunenuh/craft.pytorch

The CRAFT implementation is also adapted from an external repository. The pretrained model is downloaded from Official Google Drive.

**What we've customized for Vietnamese:**
- `run_train.py` - Training wrapper with Vietnamese-specific parameters
- `run_test.py` - Testing wrapper for benchmark datasets
- `predict_own.py` - Custom prediction script for Vietnamese dataset
- `web_ocr_app.py` - Web application integrating CRAFT detection + CRNN recognition for Vietnamese OCR
- `download_craft.py` - Download script for CRAFT pretrained model
- `test_craft_import.py` - Dependency checker for CRAFT
- Vietnamese character set configuration
- LMDB dataset preparation for Vietnamese text

---

## Training

### Prerequisites

Before training, verify that all required dependencies are installed:

```bash
python3 test_CRNN_import.py
```

This will check for:
- `torch`
- `torchvision`
- `lmdb`
- `pillow`
- `nltk`
- `natsort`

If any packages are missing, install them:

```bash
pip3 install lmdb pillow torchvision nltk natsort torch
```

### Start Training

Run the training script:

```bash
python run_train.py
```

#### Training Parameters

You can customize training by editing parameters directly in `run_train.py`. Key parameters include:

- **Data paths:**
  - `--train_data`: Path to training LMDB dataset
  - `--valid_data`: Path to validation LMDB dataset
  
- **Model architecture:**
  - `--Transformation`: TPS (Thin Plate Spline) or None
  - `--FeatureExtraction`: ResNet, VGG, RCNN, etc.
  - `--SequenceModeling`: BiLSTM or None
  - `--Prediction`: CTC or Attn
  
- **Training settings:**
  - `--batch_size`: Batch size (default: 192)
  - `--num_iter`: Number of iterations (default: 300000)
  - `--lr`: Learning rate (default: 1.0)
  - `--workers`: Number of data loading workers
  - `--saved_model`: Path to pre-trained model to continue training
  
- **Image settings:**
  - `--imgH`: Image height (default: 32)
  - `--imgW`: Image width (default: 100)
  - `--rgb`: Use RGB images (add flag for RGB, omit for grayscale)

**Example:** To modify parameters, edit `run_train.py` and adjust the values in the script.

### Output

- Trained models are saved to: `done_models/`
- Training logs show loss, accuracy, and validation metrics

---

## Testing & Prediction

### About Testing

**Important Note:** The original CRNN benchmark datasets do not include Vietnamese text. Therefore, we use `predict_own.py` to test on our custom Vietnamese dataset.

### Run Prediction

```bash
python predict_own.py
```

This script will:
1. Load your trained model from `done_models/`
2. Run predictions on your Vietnamese test dataset
3. Calculate accuracy metrics (character-level and word-level)
4. Generate detailed prediction logs

### Prediction Output

All prediction results are saved to the `predict_log/` directory:

```
predict_log/
├── prediction_results_<model_name>.txt          # Full prediction results
├── all_predictions_<model_name>.txt             # All predictions with ground truth
├── correct_predictions_<model_name>.txt         # Correctly predicted samples
├── incorrect_predictions_<model_name>.txt       # Incorrectly predicted samples
└── character_errors_<model_name>.txt            # Character-level error analysis
```

**File Descriptions:**

- **`prediction_results_*.txt`**: Overall metrics including accuracy, precision, recall
- **`all_predictions_*.txt`**: Every test sample with format: `ground_truth | prediction | status`
- **`correct_predictions_*.txt`**: Only correctly recognized text samples
- **`incorrect_predictions_*.txt`**: Failed predictions for error analysis
- **`character_errors_*.txt`**: Detailed character-level mistakes and confusion patterns

### Custom Testing Parameters

Edit `predict_own.py` to modify:
- Model path (`--saved_model`)
- Test data path (`--eval_data`)
- Image dimensions (`--imgH`, `--imgW`)
- Batch size (`--batch_size`)

---

## Web Application

The web application provides a user-friendly interface for Vietnamese OCR with text detection (CRAFT) and recognition (CRNN).

### Setup Steps

#### 1. Download CRAFT Model

Download the pre-trained CRAFT (text detection) model:

```bash
python download_craft.py
```

This script downloads `craft_mlt_25k.pth` from Google Drive:
- **Pretrained Model:** https://drive.google.com/file/d/1Jk4eGD7crsqCCg9C9VjCLkMN3ze8kutZ/view
- **Model File:** `craft_mlt_25k.pth`
- **Based on:** [craft.pytorch](https://github.com/nunenuh/craft.pytorch) repository

The model is trained on the MLT (Multi-Lingual Text) dataset and works well for detecting text in multiple languages including Vietnamese.

#### 2. Check CRAFT Dependencies

Verify CRAFT dependencies are installed:

```bash
python test_craft_import.py
```

Required packages for CRAFT:
- `torch`
- `torchvision`
- `opencv-python` (cv2)
- `numpy`
- `scipy`

If missing, install them:

```bash
pip3 install torch torchvision opencv-python numpy scipy
```

#### 3. Run Web Application

Start the web server:

```bash
python web_ocr_app.py
```

The web application will be available at: `http://localhost:5000`

### Web App Features

- **Upload Image**: Upload images containing Vietnamese text
- **Text Detection**: Automatically detect text regions using CRAFT
- **Text Recognition**: Recognize Vietnamese text using trained CRNN model
- **Visual Output**: Display detected bounding boxes and recognized text
- **Download Results**: Export recognition results

### Web App Requirements

Additional packages for web deployment (if not installed):

```bash
pip3 install flask werkzeug
```

See `requirements_web.txt` for the complete list of web dependencies.

---

## Visualization

### Jupyter Notebook for Prediction Visualization

For detailed visual analysis of predictions, use the Jupyter notebook:

```bash
jupyter notebook predict_visual_colab.ipynb
```

**Features:**

- **Visual Comparison**: Side-by-side display of images with ground truth and predictions
- **Error Analysis**: Highlight incorrectly recognized samples with visual context
- **Character-level Inspection**: Examine which characters are commonly confused
- **Confidence Scores**: View model confidence for each prediction
- **Interactive Exploration**: Filter and search through predictions

**Usage:**

1. Open `predict_visual_colab.ipynb` in Jupyter Notebook or Google Colab
2. Configure paths to your model and test dataset
3. Run cells to generate visualizations
4. Explore predictions interactively with images

This notebook is particularly useful for:
- Understanding model mistakes
- Identifying dataset biases
- Debugging recognition issues
- Presenting results visually

---

## Directory Structure

```
model/
├── README.md                           # This file
├── test_CRNN_import.py                # Check CRNN dependencies
├── test_craft_import.py               # Check CRAFT dependencies
├── download_craft.py                  # Download CRAFT model
│
├── run_train.py                       # Training script
├── train.py                           # Training implementation
├── run_test.py                        # Test on benchmark datasets
├── test.py                            # Testing implementation
├── predict_own.py                     # Predict on Vietnamese dataset
│
├── web_ocr_app.py                     # Flask web application
├── predict_visual_colab.ipynb         # Visual prediction analysis
│
├── model.py                           # CRNN model architecture
├── dataset.py                         # Dataset loading utilities
├── utils.py                           # Helper functions
│
├── modules/                           # Model components
│   ├── feature_extraction.py
│   ├── sequence_modeling.py
│   ├── prediction.py
│   └── transformation.py
│
├── pre-train/                         # Pre-trained models
│   ├── TPS-ResNet-BiLSTM-CTC.pth
│   └── README.md
│
├── done_models/                       # Saved trained models
│   └── README.md
│
├── predict_log/                       # Prediction results
│   ├── prediction_results_*.txt
│   ├── all_predictions_*.txt
│   ├── correct_predictions_*.txt
│   ├── incorrect_predictions_*.txt
│   └── character_errors_*.txt
│
└── data_Imdb/                         # Training/validation data (LMDB format)
```

---

## Quick Start Guide

### 1. Training a Model

```bash
# Check dependencies
python3 test_CRNN_import.py

# Start training (edit run_train.py for custom parameters)
python run_train.py
```

### 2. Testing the Model

```bash
# Run prediction on Vietnamese dataset
python predict_own.py

# Check results in predict_log/
ls -la predict_log/
```

### 3. Running Web Application

```bash
# Download CRAFT model
python download_craft.py

# Check CRAFT dependencies
python test_craft_import.py

# Start web server
python web_ocr_app.py
```

### 4. Visual Analysis

```bash
# Launch Jupyter notebook
jupyter notebook predict_visual_colab.ipynb
```

---

## Notes

- **GPU Recommended**: Training is significantly faster with CUDA-enabled GPU
- **Vietnamese Characters**: Ensure your character set includes all Vietnamese diacritics
- **Dataset Format**: Training data must be in LMDB format (see `../data_collection/` for dataset preparation)
- **Pre-trained Models**: Available in `pre-train/` directory for transfer learning

---

## Troubleshooting

**Issue**: Import errors when running scripts  
**Solution**: Run `test_CRNN_import.py` or `test_craft_import.py` to identify missing packages

**Issue**: Low accuracy on Vietnamese text  
**Solution**: Check that your training data includes sufficient Vietnamese samples with diacritics

**Issue**: Web app doesn't detect text  
**Solution**: Ensure CRAFT model is downloaded (`download_craft.py`) and dependencies are installed

**Issue**: CUDA out of memory during training  
**Solution**: Reduce `batch_size` in `run_train.py`

---

## Repository Attribution

### Text Recognition (CRNN)

**Core Implementation:** This project builds upon [deep-text-recognition-benchmark](https://github.com/clovaai/deep-text-recognition-benchmark) by Clova AI Research.

The benchmark repository provides:
- Multiple feature extraction backbones (ResNet, VGG, RCNN, etc.)
- Various sequence modeling options (BiLSTM, etc.)
- Different prediction methods (CTC, Attention)
- Transformation modules (TPS - Thin Plate Spline)
- Comprehensive training and evaluation framework

We've adapted and extended this framework specifically for Vietnamese text recognition.

### Text Detection (CRAFT)

**Implementation:** Based on [craft.pytorch](https://github.com/nunenuh/craft.pytorch) by Nunenuh.

CRAFT provides:
- Character-level text detection
- Multi-lingual text support
- Pretrained models for various datasets
- Word-level and character-level bounding boxes

**Pretrained Model:** `craft_mlt_25k.pth` from [Google Drive](https://drive.google.com/file/d/1Jk4eGD7crsqCCg9C9VjCLkMN3ze8kutZ/view)

---

## References

### Repositories
- **deep-text-recognition-benchmark**: [GitHub Repository](https://github.com/clovaai/deep-text-recognition-benchmark)
- **craft.pytorch**: [GitHub Repository](https://github.com/nunenuh/craft.pytorch)
- **CRAFT Pretrained Model**: [Google Drive - craft_mlt_25k.pth](https://drive.google.com/file/d/1Jk4eGD7crsqCCg9C9VjCLkMN3ze8kutZ/view)

### Papers
- **CRNN Paper**: [An End-to-End Trainable Neural Network for Image-based Sequence Recognition](https://arxiv.org/abs/1507.05717)
- **CRAFT Paper**: [Character Region Awareness for Text Detection](https://arxiv.org/abs/1904.01941)
- **Spatial Transformer Networks**: [Paper](https://arxiv.org/abs/1506.02025) (for TPS transformation)
