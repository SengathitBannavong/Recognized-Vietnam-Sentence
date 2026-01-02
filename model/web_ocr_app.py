#!/usr/bin/env python3
"""
Web OCR Application with CRAFT Text Detection + CRNN Recognition
- Upload image on left side
- Show predicted text on right side
- Uses CRAFT to detect and crop text regions
- Uses TPS-ResNet-BiLSTM-CTC for OCR
"""

import os
import sys
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
from PIL import Image, ImageDraw, ImageFont
import gradio as gr
from collections import OrderedDict
import torchvision.transforms as transforms
import math

# Add craft.pytorch to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'craft.pytorch'))

# Import CRAFT from craft.pytorch
from craft.models.craft import CRAFT
from craft.utils import imgproc, craft_utils

# Import CRNN model components
from model import Model
from utils import CTCLabelConverter

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ===========================
# CRAFT Model Setup
# ===========================

def load_craft_model(model_path='done_models/craft_mlt_25k.pth'):
    """Load CRAFT model"""
    if not os.path.exists(model_path):
        print(f'⚠️  CRAFT model not found: {model_path}')
        print('   The app will work without text detection (direct OCR only)')
        print('   To use CRAFT detection:')
        print('   1. Download from: https://drive.google.com/open?id=1Jk4eGD7crsqCCg9C9VjCLkMN3ze8kutZ')
        print('   2. Save to: done_models/craft_mlt_25k.pth')
        print('   3. Restart the app')
        return None
    
    try:
        # Create CRAFT model using craft.pytorch implementation
        net = CRAFT(pretrained=False, freeze=False)
        
        print(f'Loading CRAFT model from {model_path}')
        state_dict = torch.load(model_path, map_location=device)
        
        # Handle DataParallel wrapper
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            name = k.replace('module.', '')
            new_state_dict[name] = v
        
        net.load_state_dict(new_state_dict)
        print('✅ CRAFT model loaded successfully')
        
        net.to(device)
        net.eval()
        return net
    except Exception as e:
        print(f'⚠️  Error loading CRAFT model: {e}')
        print('   The app will continue without CRAFT (direct OCR only)')
        import traceback
        traceback.print_exc()
        return None


def merge_boxes_to_lines(boxes, y_threshold=20):
    """Merge word-level boxes into sentence-level boxes (horizontal lines)"""
    # Handle None or empty boxes
    if boxes is None:
        return []
    
    # Convert to list if numpy array
    if isinstance(boxes, np.ndarray):
        boxes = boxes.tolist()
    
    if len(boxes) == 0:
        return []
    
    # Convert boxes to simple format: [x_min, y_min, x_max, y_max]
    simple_boxes = []
    for box in boxes:
        if box is None:
            continue
        box_array = np.array(box, dtype=np.float32)
        x_min = float(box_array[:, 0].min())
        y_min = float(box_array[:, 1].min())
        x_max = float(box_array[:, 0].max())
        y_max = float(box_array[:, 1].max())
        simple_boxes.append([x_min, y_min, x_max, y_max])
    
    if len(simple_boxes) == 0:
        return []
    
    # Sort boxes by y_min (top to bottom)
    simple_boxes.sort(key=lambda b: b[1])
    
    # Group boxes into lines based on y-coordinate proximity
    lines = []
    current_line = [simple_boxes[0]]
    
    for box in simple_boxes[1:]:
        # Check if box is on the same line as current_line
        current_y_center = sum([b[1] + b[3] for b in current_line]) / (2 * len(current_line))
        box_y_center = (box[1] + box[3]) / 2
        
        if abs(box_y_center - current_y_center) < y_threshold:
            # Same line - add to current line
            current_line.append(box)
        else:
            # New line - save current line and start new one
            lines.append(current_line)
            current_line = [box]
    
    # Don't forget the last line
    lines.append(current_line)
    
    # Merge each line into a single bounding box
    merged_boxes = []
    for line in lines:
        # Sort boxes in line by x coordinate (left to right)
        line.sort(key=lambda b: b[0])
        
        # Create merged box spanning the entire line
        x_min = min([b[0] for b in line])
        y_min = min([b[1] for b in line])
        x_max = max([b[2] for b in line])
        y_max = max([b[3] for b in line])
        
        # Convert back to 4-point format for consistency
        merged_box = [
            [x_min, y_min],
            [x_max, y_min],
            [x_max, y_max],
            [x_min, y_max]
        ]
        merged_boxes.append(merged_box)
    
    return merged_boxes


def detect_text_regions(image, craft_net, text_threshold=0.7, link_threshold=0.4, 
                        low_text=0.4, canvas_size=1280, mag_ratio=1.5, merge_to_lines=True):
    """Detect text regions using CRAFT and optionally merge into sentence-level boxes"""
    if craft_net is None:
        # Return entire image if CRAFT not available
        h, w = image.shape[:2]
        return [[[0, 0], [w, 0], [w, h], [0, h]]]
    
    # Resize image
    img_resized, target_ratio, size_heatmap = imgproc.resize_aspect_ratio(
        image, canvas_size, interpolation=cv2.INTER_LINEAR, mag_ratio=mag_ratio
    )
    ratio_h = ratio_w = 1 / target_ratio
    
    # Preprocessing - normalize with ImageNet mean/variance
    x = imgproc.normalizeMeanVariance(img_resized)
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0)
    x = x.to(device)
    
    # Forward pass
    with torch.no_grad():
        y, feature = craft_net(x)
    
    # Make score and link map
    score_text = y[0, :, :, 0].cpu().numpy()
    score_link = y[0, :, :, 1].cpu().numpy()
    
    # Get bounding boxes using CRAFT utils
    boxes, polys = craft_utils.getDetBoxes(
        score_text, score_link, text_threshold, link_threshold, low_text, poly=False
    )
    
    # Adjust coordinates for ratio
    boxes = craft_utils.adjustResultCoordinates(boxes, ratio_w, ratio_h)
    
    # Convert to list and filter None values
    if boxes is not None:
        if isinstance(boxes, np.ndarray):
            boxes = boxes.tolist()
        boxes = [b for b in boxes if b is not None]
    else:
        boxes = []
    
    # Merge word-level boxes into sentence-level boxes
    if merge_to_lines and len(boxes) > 0:
        boxes = merge_boxes_to_lines(boxes, y_threshold=30)
    
    return boxes if boxes else []


# ===========================
# CRNN Model Setup
# ===========================

class NormalizePAD:
    def __init__(self, max_size, PAD_type='right'):
        self.toTensor = transforms.ToTensor()
        self.max_size = max_size
        self.max_width_half = math.floor(max_size[2] / 2)
        self.PAD_type = PAD_type
    
    def __call__(self, img):
        img = self.toTensor(img)
        img.sub_(0.5).div_(0.5)
        c, h, w = img.size()
        Pad_img = torch.FloatTensor(*self.max_size).fill_(0)
        Pad_img[:, :, :w] = img
        if self.max_size[2] != w:
            Pad_img[:, :, w:] = img[:, :, w - 1].unsqueeze(2).expand(c, h, self.max_size[2] - w)
        return Pad_img


class OCRConfig:
    """OCR Model Configuration"""
    def __init__(self):
        self.Transformation = 'TPS'
        self.FeatureExtraction = 'ResNet'
        self.SequenceModeling = 'BiLSTM'
        self.Prediction = 'CTC'
        self.num_fiducial = 20
        self.input_channel = 1
        self.output_channel = 512
        self.hidden_size = 256
        self.imgH = 64
        self.imgW = 800
        self.rgb = False
        self.batch_max_length = 100
        self.character = ' aAàÀảẢãÃáÁạẠăĂằẰẳẲẵẴắẮặẶâÂầẦẩẨẫẪấẤậẬbBcCdDđĐeEèÈẻẺẽẼéÉẹẸêÊềỀểỂễỄếẾệỆfFgGhHiIìÌỉỈĩĨíÍịỊjJkKlLmMnNoOòÒỏỎõÕóÓọỌôÔồỒổỔỗỖốỐộỘơƠờỜởỞỡỠớỚợỢpPqQrRsStTuUùÙủỦũŨúÚụỤưƯừỪửỬữỮứỨựỰvVwWxXyYỳỲỷỶỹỸýÝỵỴzZ0123456789!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~'
        self.sensitive = False
        self.PAD = True


def load_ocr_model(model_path='done_models/best_norm_80_percent.pth'):
    """Load OCR model"""
    opt = OCRConfig()
    converter = CTCLabelConverter(opt.character)
    opt.num_class = len(converter.character)
    
    model = Model(opt)
    model = nn.DataParallel(model).to(device)
    
    if os.path.exists(model_path):
        print(f'Loading OCR model from {model_path}')
        model.load_state_dict(torch.load(model_path, map_location=device))
        print('✅ OCR model loaded')
    else:
        print(f'❌ OCR model not found: {model_path}')
        return None, None, None
    
    model.eval()
    return model, converter, opt


def preprocess_for_ocr(image, opt):
    """Preprocess image for OCR"""
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    
    # Convert to grayscale
    image = image.convert('L')
    
    # Resize with padding
    input_channel = 1
    transform = NormalizePAD((input_channel, opt.imgH, opt.imgW))
    w, h = image.size
    ratio = w / float(h)
    if math.ceil(opt.imgH * ratio) > opt.imgW:
        resized_w = opt.imgW
    else:
        resized_w = math.ceil(opt.imgH * ratio)
    resized_image = image.resize((resized_w, opt.imgH), Image.BICUBIC)
    resized_image = transform(resized_image)
    
    return resized_image.unsqueeze(0)


def predict_text(image, model, converter, opt):
    """Predict text from image"""
    image_tensor = preprocess_for_ocr(image, opt).to(device)
    
    batch_size = 1
    length_for_pred = torch.IntTensor([opt.batch_max_length] * batch_size).to(device)
    text_for_pred = torch.LongTensor(batch_size, opt.batch_max_length + 1).fill_(0).to(device)
    
    with torch.no_grad():
        preds = model(image_tensor, text_for_pred)
        preds_size = torch.IntTensor([preds.size(1)] * batch_size)
        _, preds_index = preds.max(2)
        preds_str = converter.decode(preds_index.data, preds_size.data)[0]
    
    return preds_str


# ===========================
# Web Application
# ===========================

def resize_crop_for_crnn(cropped_image, target_height=64, max_width=800):
    """Resize cropped region to match CRNN input size while maintaining aspect ratio"""
    h, w = cropped_image.shape[:2]
    
    # Calculate new dimensions maintaining aspect ratio
    ratio = target_height / float(h)
    new_width = int(w * ratio)
    
    # Limit width to max_width
    if new_width > max_width:
        new_width = max_width
        ratio = max_width / float(w)
        target_height = int(h * ratio)
    
    # Resize image
    resized = cv2.resize(cropped_image, (new_width, target_height), interpolation=cv2.INTER_CUBIC)
    
    # Add padding if width is less than max_width
    if new_width < max_width:
        # Create padded image
        padded = np.ones((target_height, max_width, 3), dtype=np.uint8) * 255  # White padding
        padded[:, :new_width] = resized
        return padded
    
    return resized


def draw_text_on_image(image, text, position, font_size=20, color=(0, 255, 0)):
    """Draw Vietnamese text on image using PIL (supports Unicode)"""
    # Convert BGR to RGB for PIL
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(pil_img)
    
    # Try to use a Unicode font, fallback to default
    try:
        # Try common Unicode fonts
        font_paths = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",  # macOS
            "C:\\Windows\\Fonts\\arial.ttf",  # Windows
        ]
        font = None
        for font_path in font_paths:
            if os.path.exists(font_path):
                font = ImageFont.truetype(font_path, font_size)
                break
        if font is None:
            font = ImageFont.load_default()
    except:
        font = ImageFont.load_default()
    
    # Draw text
    draw.text(position, text, font=font, fill=color)
    
    # Convert back to BGR for OpenCV
    result = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    return result


def process_image(input_image, use_craft=True):
    """Process uploaded image and return predictions"""
    if input_image is None:
        return None, "Please upload an image"
    
    try:
        # Convert to numpy array
        if isinstance(input_image, Image.Image):
            img = np.array(input_image)
        else:
            img = input_image
        
        # Convert RGB to BGR for OpenCV
        if len(img.shape) == 2:
            img_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            img_bgr = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
        else:
            img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        
        results = []
        annotated_image = img_bgr.copy()
        
        if use_craft and craft_model is not None:
            # Detect text regions (merged into sentence-level boxes)
            boxes = detect_text_regions(img_bgr, craft_model, merge_to_lines=True)
            
            # Process each detected region
            for i, box in enumerate(boxes):
                # Get bounding box
                box_array = np.array(box, dtype=np.int32)
                x_min = max(0, box_array[:, 0].min())
                y_min = max(0, box_array[:, 1].min())
                x_max = min(img_bgr.shape[1], box_array[:, 0].max())
                y_max = min(img_bgr.shape[0], box_array[:, 1].max())
                
                # Crop region
                cropped = img_bgr[y_min:y_max, x_min:x_max]
                
                if cropped.size == 0:
                    continue
                
                # Resize cropped region to optimal CRNN size (64 height, up to 800 width)
                cropped_resized = resize_crop_for_crnn(cropped, target_height=64, max_width=800)
                
                # Predict text
                if ocr_model is not None:
                    text = predict_text(cropped_resized, ocr_model, ocr_converter, ocr_config)
                    results.append(f"Region {i+1}: {text}")
                    
                    # Draw box on image
                    cv2.polylines(annotated_image, [box_array], True, (0, 255, 0), 2)
                    
                    # Draw text using PIL (supports Vietnamese)
                    text_position = (x_min, max(0, y_min - 25))
                    annotated_image = draw_text_on_image(annotated_image, text, text_position, font_size=20, color=(0, 255, 0))
        else:
            # Process entire image without detection
            if ocr_model is not None:
                text = predict_text(img_bgr, ocr_model, ocr_converter, ocr_config)
                results.append(text)
        
        # Convert back to RGB for display
        annotated_image = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
        
        # Format results
        if results:
            result_text = "\n".join(results)
        else:
            result_text = "No text detected"
        
        return annotated_image, result_text
        
    except Exception as e:
        return None, f"Error processing image: {str(e)}"


# ===========================
# Initialize Models
# ===========================

print("Initializing models...")
print(f"Using device: {device}")

# Load CRAFT model
craft_model = load_craft_model('done_models/craft_mlt_25k.pth')

# Load OCR model
ocr_model, ocr_converter, ocr_config = load_ocr_model('done_models/best_norm_80_percent.pth')

if ocr_model is None:
    print("❌ Failed to load OCR model. Please check the model path.")
    sys.exit(1)

print("\n✅ All models loaded successfully!")

# ===========================
# Gradio Interface
# ===========================

# Create Gradio interface
with gr.Blocks(title="Vietnamese OCR with CRAFT + CRNN") as demo:
    gr.Markdown("""
    # 🔍 Vietnamese Text Recognition
    ### CRAFT Text Detection + TPS-ResNet-BiLSTM-CTC CRNN Recognition
    Upload an image and get text predictions with bounding boxes
    
    **Note:** CRAFT detects text and merges regions into sentence-level boxes for better CRNN prediction
    """)
    
    with gr.Row():
        with gr.Column():
            gr.Markdown("### 📤 Upload Image")
            input_image = gr.Image(label="Input Image", type="numpy")
            use_craft_checkbox = gr.Checkbox(label="Use CRAFT for text detection", value=True)
            submit_btn = gr.Button("🚀 Predict Text", variant="primary", size="lg")
        
        with gr.Column():
            gr.Markdown("### 📝 Prediction Results")
            output_image = gr.Image(label="Detected Text Regions")
            output_text = gr.Textbox(label="Recognized Text", lines=10, 
                                     placeholder="Text will appear here...")
    
    
    # Event handler
    submit_btn.click(
        fn=process_image,
        inputs=[input_image, use_craft_checkbox],
        outputs=[output_image, output_text]
    )

# Launch the app
if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        debug=True
    )
