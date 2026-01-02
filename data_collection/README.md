# Data Collection Pipeline

This directory contains scripts for generating synthetic Vietnamese text recognition training data.

## Pipeline Overview

Follow these steps in order to generate a complete dataset:

```
1. clone_trdg.py
   ↓
2. collection.py
   ↓
3. clean_raw_to_sentence.py
   ↓
4. [Optional] check_*.py
   ↓
5. generate_photo_trdg.py
   ↓
6. imdb/create_lmdb_dataset.py
```

---

## Step-by-Step Instructions

### 1. Clone TRDG Library

**Script:** `clone_trdg.py`

Clone the TextRecognitionDataGenerator repository and rename it to `trdg_src`.

```bash
python clone_trdg.py
```

**Output:** `trdg_src/` directory containing the text generation library.

---

### 2. Collect Raw Text Data

**Script:** `collection.py`

Collect Vietnamese text data from various sources.

```bash
python collection.py
```

**Output:** Raw text data saved to `text/rawtext.txt`

---

### 3. Clean and Process Text

**Script:** `clean_raw_to_sentence.py`

Clean the raw text data and convert it into properly formatted sentences suitable for text recognition training.

```bash
python clean_raw_to_sentence.py
```

**Input:** `text/rawtext.txt`  
**Output:** `text/vn_train.txt` (or similar processed text file)

---

### 4. [Optional] Validation Checks

Run validation scripts to ensure data quality:

#### Check Maximum Height/Width
**Script:** `check_max_hw.py`

Analyzes image dimensions to ensure they fit within desired constraints.

```bash
python check_max_hw.py
```

#### Check Vietnamese Fonts
**Script:** `check_vn_fonts.py`

Validates that fonts in the `font/` directory support Vietnamese characters properly.

```bash
python check_vn_fonts.py
```

---

### 5. Generate Synthetic Images

**Script:** `generate_photo_trdg.py`

Generate photo-realistic text images using the TRDG library.

```bash
python generate_photo_trdg.py --count 1000
```

**Options:**
- `--count`: Number of images to generate (default: all lines in text file)
- `--text-file`: Path to text file (default: `text/vn_val.txt`)
- `--size`: Image height in pixels (default: 64)
- `--out-dir`: Output directory (default: `./imdb`)
- `--handwritten`: Generate handwritten-style text

**Output:**
- Images: `imdb/photo/*.jpg`
- Labels: `imdb/labels.txt` (format: `filename.jpg\ttext_content`)

**Requirements:**
- Background images in `backgrounds/` directory
- Font files in `font/` directory (`.ttf` or `.otf` format)

---

### 6. Create LMDB Dataset

**Script:** `imdb/create_lmdb_dataset.py`

Convert the generated images and labels into LMDB format for efficient training.

```bash
cd imdb
python create_lmdb_dataset.py
```

**Input:**
- `imdb/photo/*.jpg`
- `imdb/labels.txt`

**Output:** LMDB database files for training/validation

Alternatively, you can use the provided shell script:

```bash
cd imdb
bash run.sh
```

---

## Directory Structure

```
data_collection/
├── README.md                    # This file
├── clone_trdg.py               # Step 1: Clone TRDG library
├── collection.py               # Step 2: Collect raw text
├── clean_raw_to_sentence.py    # Step 3: Clean and process text
├── check_max_hw.py             # Optional: Check image dimensions
├── check_vn_fonts.py           # Optional: Validate Vietnamese fonts
├── generate_photo_trdg.py      # Step 5: Generate synthetic images
├── trdg_src/                   # TRDG library (created by step 1)
├── backgrounds/                # Background images for generation
├── font/                       # Vietnamese-compatible fonts
├── text/
│   ├── rawtext.txt            # Raw collected text (from step 2)
│   └── vn_train.txt           # Processed training text (from step 3)
└── imdb/
    ├── create_lmdb_dataset.py # Step 6: Create LMDB dataset
    ├── run.sh                 # Helper script for LMDB creation
    ├── labels.txt             # Generated labels (from step 5)
    └── photo/                 # Generated images (from step 5)
```

---

## Notes

- Ensure you have `git` installed before running `clone_trdg.py`
- Add Vietnamese-compatible `.ttf` or `.otf` fonts to the `font/` directory
- Add background images to the `backgrounds/` directory for realistic text generation
- The pipeline is designed for Vietnamese text but can be adapted for other languages

---

## Quick Start (Full Pipeline)

```bash
# 1. Clone TRDG
python clone_trdg.py

# 2. Collect text data
python collection.py

# 3. Clean and process
python clean_raw_to_sentence.py

# 4. Optional checks
python check_vn_fonts.py
python check_max_hw.py

# 5. Generate images
python generate_photo_trdg.py --count 1000

# 6. Create LMDB dataset
cd imdb
python create_lmdb_dataset.py
```
