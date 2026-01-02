# Vietnamese Text Recognition System

A complete system for Vietnamese text recognition using CRNN (Convolutional Recurrent Neural Network) with synthetic data generation and web testing.

---

## Overview

This project provides a comprehensive pipeline for:
1. **Generating synthetic Vietnamese text datasets** using TRDG
2. **Training CRNN models** for Vietnamese text recognition
3. **Testing and evaluating** model performance

---

## Project Structure

```
recognized_vn_text/
├── README.md                    # This file
├── test_CRNN_import.py         # Quick dependency checker
│
├── data_collection/            # Data generation pipeline
│   ├── README.md              # Detailed data collection guide
│   ├── clone_trdg.py          # Clone TRDG library
│   ├── collection.py          # Collect raw Vietnamese text
│   ├── clean_raw_to_sentence.py  # Process and clean text
│   ├── generate_photo_trdg.py    # Generate synthetic images
│   ├── check_vn_fonts.py      # Validate Vietnamese fonts
│   ├── check_max_hw.py        # Check image dimensions
│   ├── backgrounds/           # Background images for generation
│   ├── font/                  # Vietnamese-compatible fonts
│   ├── text/                  # Text files (raw and processed)
│   └── imdb/                  # Generated dataset
│       ├── photo/             # Generated images
│       ├── labels.txt         # Image labels
│       └── create_lmdb_dataset.py  # Convert to LMDB format
│
└── model/                      # Training, testing, and deployment
    ├── README.md              # Detailed model guide
    ├── test_CRNN_import.py    # Check CRNN dependencies
    ├── test_craft_import.py   # Check CRAFT dependencies
    ├── download_craft.py      # Download CRAFT pretrained model
    ├── run_train.py           # Training script
    ├── predict_own.py         # Prediction on Vietnamese dataset
    ├── web_ocr_app.py         # Web application
    ├── predict_visual_colab.ipynb  # Visual prediction analysis
    ├── model.py               # CRNN architecture
    ├── train.py               # Training implementation
    ├── test.py                # Testing implementation
    ├── dataset.py             # Dataset utilities
    ├── utils.py               # Helper functions
    ├── modules/               # Model components
    ├── pre-train/             # Pretrained models
    ├── done_models/           # Saved trained models
    ├── predict_log/           # Prediction results
    └── data_Imdb/             # LMDB training/validation data
```
---

## Dependencies
### Core Requirements
```bash
# For data generation
pip3 install pillow

# For model training and testing
pip3 install torch torchvision lmdb pillow nltk natsort

# For web application
pip3 install flask werkzeug opencv-python numpy scipy

# For visualization
pip3 install jupyter matplotlib
```

### External Repositories

This project builds upon:

1. **TextRecognitionDataGenerator** (Data generation)
   - Repository: https://github.com/Belval/TextRecognitionDataGenerator
   - Used for: Synthetic Vietnamese text image generation

2. **deep-text-recognition-benchmark** (CRNN model)
   - Repository: https://github.com/clovaai/deep-text-recognition-benchmark
   - Used for: Model architecture, training, and testing

3. **craft.pytorch** (Text detection)
   - Repository: https://github.com/nunenuh/craft.pytorch
   - Pretrained model: [craft_mlt_25k.pth](https://drive.google.com/file/d/1Jk4eGD7crsqCCg9C9VjCLkMN3ze8kutZ/view)
   - Used for: Text detection in web application

---

## Training

Colab Pro (T4 GPU), CUDA-enabled runtime, Python 3.7–3.9.

Suggested defaults and tips
- Pretrained: place weights in model/pre-train/ to resume/finetune  
- Batch size: 32 (reduce to 16 or 8 on OOM)  
- Learning rate: 1e-3 (use 1e-4 for finetune)  
- Image size: H=64, W=800 (adjust per dataset)  
- Max iterations: 100k (tune for your dataset)  
- Optimizer: Adam; consider schedulers for long runs  
- Use mixed precision (torch.cuda.amp) to save memory  
- Save checkpoints to model/save_models/ and monitor with TensorBoard

Colab-specific tips
- Mount Google Drive to persist checkpoints and logs  
- Set runtime to GPU (T4) and enable high-RAM if available  
- Use num_workers=0/1 if DataLoader causes issues in Colab

---
## Customization

### Adjust Training Parameters

Edit `model/run_train.py` to customize:
- Model architecture (TPS, ResNet, BiLSTM, CTC)
- Batch size and learning rate
- Number of training iterations
- Image dimensions
- Character set

### Add Custom Fonts

1. Add `.ttf` or `.otf` files to `data_collection/font/`
2. Verify Vietnamese support: `python check_vn_fonts.py`

### Add Custom Background Images

Add images to `data_collection/backgrounds/` for more realistic synthetic data.

### Modify Character Set

Edit the character set in model files to include/exclude specific Vietnamese characters or symbols.

---

## Troubleshooting

### Data Generation Issues

**Problem:** No fonts found  
**Solution:** Add Vietnamese-compatible `.ttf` fonts to `data_collection/font/`

**Problem:** TRDG import error  
**Solution:** Run `python clone_trdg.py` to download the TRDG library

### Training Issues

**Problem:** Import errors  
**Solution:** Run `python3 test_CRNN_import.py` and install missing packages

**Problem:** CUDA out of memory  
**Solution:** Reduce `batch_size` in `run_train.py`

**Problem:** Low accuracy  
**Solution:** Generate more training data or train for more iterations

### Web Application Issues

**Problem:** CRAFT model not found  
**Solution:** Run `python download_craft.py`

**Problem:** Text detection not working  
**Solution:** Run `python test_craft_import.py` and install missing dependencies

**Problem:** Recognition errors  
**Solution:** Ensure you have a trained model in `done_models/` directory

---

## Performance Tips

1. **Use GPU:** Training is 10-50x faster with CUDA-enabled GPU
2. **Batch Size:** Increase batch size if you have more GPU memory
3. **Data Augmentation:** Use various backgrounds and fonts for better generalization
4. **Pre-training:** Start with pretrained models in `model/pre-train/`
5. **Dataset Size:** More training data generally improves accuracy
6. **Image Quality:** Higher resolution images may improve accuracy but slow training

---

## References

### Papers
- [CRNN: An End-to-End Trainable Neural Network for Image-based Sequence Recognition](https://arxiv.org/abs/1507.05717)
- [CRAFT: Character Region Awareness for Text Detection](https://arxiv.org/abs/1904.01941)

### Repositories
- [TextRecognitionDataGenerator](https://github.com/Belval/TextRecognitionDataGenerator)
- [deep-text-recognition-benchmark](https://github.com/clovaai/deep-text-recognition-benchmark)
- [craft.pytorch](https://github.com/nunenuh/craft.pytorch)

---

## License

This project adapts code from multiple open-source repositories. Please refer to the original repositories for their respective licenses:
- TextRecognitionDataGenerator: MIT License
- deep-text-recognition-benchmark: Apache License 2.0
- craft.pytorch: MIT License

---

## Acknowledgments

This project builds upon excellent work from:
- Clova AI Research (deep-text-recognition-benchmark)
- Belval (TextRecognitionDataGenerator)
- Nunenuh (craft.pytorch)
- The Vietnamese NLP community

---
For detailed documentation:
- Data Collection: See [data_collection/README.md](data_collection/README.md)
- Model Training & Deployment: See [model/README.md](model/README.md)

For issues or questions, please check the troubleshooting sections in the respective README files.
