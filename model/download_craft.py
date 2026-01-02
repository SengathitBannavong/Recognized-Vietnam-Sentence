#!/usr/bin/env python3
"""
Download CRAFT model weights
"""
import os
import gdown

def download_craft_model():
    """Download CRAFT model from Google Drive"""
    model_dir = 'done_models'
    model_path = os.path.join(model_dir, 'craft_mlt_25k.pth')
    
    if os.path.exists(model_path):
        print(f'✅ CRAFT model already exists: {model_path}')
        return True
    
    os.makedirs(model_dir, exist_ok=True)
    
    print('Downloading CRAFT model...')
    # CRAFT MLT model from official repository
    url = 'https://drive.google.com/uc?id=1Jk4eGD7crsqCCg9C9VjCLkMN3ze8kutZ'
    
    try:
        gdown.download(url, model_path, quiet=False)
        print(f'✅ CRAFT model downloaded to: {model_path}')
        return True
    except Exception as e:
        print(f'❌ Failed to download CRAFT model: {e}')
        print('\nPlease download manually from:')
        print('https://drive.google.com/open?id=1Jk4eGD7crsqCCg9C9VjCLkMN3ze8kutZ')
        print(f'And save to: {model_path}')
        return False

if __name__ == '__main__':
    download_craft_model()
