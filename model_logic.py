import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import os

# 1. GLOBAL SETTINGS & MODEL LOADING
# Get the absolute path to the current folder to prevent "File Not Found" errors
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'loveda_unet.h5')

# Global variable for the model
model = None

def get_model():
    """
    Helper to ensure model is loaded once and accessible across threads.
    Implements a thread-safe-style singleton check.
    """
    global model
    if model is None:
        if os.path.exists(MODEL_PATH):
            try:
                # compile=False is used because we only need the model for inference
                model = load_model(MODEL_PATH, compile=False)
                print(f"--- SUCCESS: AI Model Loaded from {MODEL_PATH} ---")
            except Exception as e:
                print(f"--- ERROR: Failed to load model: {e} ---")
        else:
            print(f"--- ERROR: Model not found at {MODEL_PATH} ---")
    return model

# 2. LOVEDA COLOR MAPPING (BGR for OpenCV)
# Mapping IDs to colors for the visual mask display
COLOR_MAP = {
    0: [30, 30, 30],    # Background -> Dark Gray
    1: [0, 0, 255],     # Building (Urban) -> Red
    2: [70, 70, 70],    # Road -> Gray
    3: [180, 100, 50],  # Water -> Blue (BGR)
    4: [0, 215, 255],   # Barren -> Yellow
    5: [0, 100, 0],     # Forest -> Dark Green
    6: [0, 255, 0],     # Agricultural -> Light Green
}

def analyze_satellite_image(img_path, output_path=None):
    """
    Processes the image and returns a dictionary of land-cover percentages.
    If output_path is provided, it saves the colored mask image there.
    """
    current_model = get_model()
    
    # Return zeroed stats if model or file is missing to prevent UI crashes
    default_stats = {
        "urban": 0.0, 
        "road": 0.0, 
        "water": 0.0, 
        "barren": 0.0, 
        "vegetation": 0.0
    }

    if current_model is None:
        return default_stats

    # 1. Read Image
    if not os.path.exists(img_path):
        print(f"File not found: {img_path}")
        return default_stats
        
    img = cv2.imread(img_path)
    if img is None:
        print(f"Failed to decode image: {img_path}")
        return default_stats
    
    original_h, original_w = img.shape[:2]

    # 2. Preprocess
    # Model expects 256x256. Using INTER_AREA for downscaling (better quality)
    # We convert to RGB because OpenCV reads in BGR, but models are usually trained on RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (256, 256), interpolation=cv2.INTER_AREA)
    
    # Normalize (0-1 range) and add batch dimension
    img_input = np.expand_dims(img_resized / 255.0, axis=0).astype('float32')

    # 3. AI Prediction
    try:
        prediction = current_model.predict(img_input, verbose=0)[0]
        mask = np.argmax(prediction, axis=-1)
    except Exception as e:
        print(f"Prediction Error: {e}")
        return default_stats

    # 4. Calculate Percentages for Database
    total_pixels = mask.size
    
    # Logic: Sum of pixels for a class / total pixels * 100
    # Grouping Forest (5) and Agricultural (6) into 'vegetation'
    stats = {
        'urban': round((np.sum(mask == 1) / total_pixels) * 100, 2),
        'road': round((np.sum(mask == 2) / total_pixels) * 100, 2),
        'water': round((np.sum(mask == 3) / total_pixels) * 100, 2),
        'barren': round((np.sum(mask == 4) / total_pixels) * 100, 2),
        'vegetation': round((np.sum((mask == 5) | (mask == 6)) / total_pixels) * 100, 2)
    }

    # 5. Create Colored Mask for the Website UI
    color_mask = np.zeros((256, 256, 3), dtype=np.uint8)
    
    for class_id, color_bgr in COLOR_MAP.items():
        color_mask[mask == class_id] = color_bgr

    # Resize back to original dimensions using INTER_NEAREST to keep clean class edges
    # This ensures the mask perfectly overlays the original uploaded image
    final_mask_display = cv2.resize(
        color_mask, 
        (original_w, original_h), 
        interpolation=cv2.INTER_NEAREST
    )

    # 6. Save mask if output_path is provided
    if output_path:
        try:
            # Ensure directory exists
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            cv2.imwrite(output_path, final_mask_display)
        except Exception as e:
            print(f"Failed to save mask to {output_path}: {e}")

    return stats