import os
# CRITICAL: This MUST come before importing segmentation_models
os.environ["SM_FRAMEWORK"] = "tf.keras"

import cv2
import numpy as np
import tensorflow as tf
print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))
import segmentation_models as sm
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping

# Explicitly set the framework again to be safe
sm.set_framework('tf.keras')

# 1. SETTINGS
BACKBONE = 'resnet34'
preprocess_input = sm.get_preprocessing(BACKBONE)

# Path Configuration - Ensure these folders exist!
TRAIN_IMG_DIR = 'data/train/images'
TRAIN_MASK_DIR = 'data/train/masks'
VAL_IMG_DIR = 'data/val/images'
VAL_MASK_DIR = 'data/val/masks'

IMG_SIZE = 256
BATCH_SIZE = 8
CLASSES = 7 
EPOCHS = 50

# 2. DATA GENERATOR
class LoveDAGenerator(tf.keras.utils.Sequence):
    def __init__(self, img_dir, mask_dir, batch_size, img_size, preprocess=None, **kwargs):
        super().__init__(**kwargs)
        # Only grab valid image files
        self.ids = [f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.batch_size = batch_size
        self.img_size = img_size
        self.preprocess = preprocess

    def __len__(self):
        return len(self.ids) // self.batch_size

    def __getitem__(self, i):
        files = self.ids[i * self.batch_size : (i + 1) * self.batch_size]
        imgs, masks = [], []
        
        for f in files:
            # 1. Load Image
            img = cv2.imread(os.path.join(self.img_dir, f))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (self.img_size, self.img_size))
            
            # 2. Load Mask (Matches name with image)
            mask_name = f.replace('.jpg', '.png').replace('.jpeg', '.png')
            mask_path = os.path.join(self.mask_dir, mask_name)
            
            mask = cv2.imread(mask_path, 0) # Grayscale
            if mask is None: continue # Skip if mask file is missing
            
            mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

            # 3. Data Cleaning (Fixes IndexError: index 7 out of bounds)
            mask[mask >= CLASSES] = 0 
            
            imgs.append(img)
            masks.append(mask)
            
        imgs = np.array(imgs, dtype='float32')
        if self.preprocess:
            imgs = self.preprocess(imgs)
            
        # 4. One-Hot Encoding and Dtype Sync (Fixes TypeError float64 vs float32)
        masks = np.array(masks, dtype='int')
        masks = tf.keras.utils.to_categorical(masks, num_classes=CLASSES)
        masks = masks.astype('float32') # Force float32 to match image type
        
        return imgs, masks

# 3. INITIALIZE MODEL
print("--- Initializing ResNet-Unet Hybrid ---")
model = sm.Unet(
    BACKBONE, 
    classes=CLASSES, 
    encoder_weights='imagenet', 
    encoder_freeze=False,
    activation='softmax',
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

# 4. COMPILE
dice_loss = sm.losses.DiceLoss()
focal_loss = sm.losses.CategoricalFocalLoss()
total_loss = dice_loss + (1 * focal_loss)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss=total_loss,
    metrics=[sm.metrics.IOUScore(threshold=0.5), sm.metrics.FScore(threshold=0.5)]
)

# 5. PREPARE DATA
train_gen = LoveDAGenerator(TRAIN_IMG_DIR, TRAIN_MASK_DIR, BATCH_SIZE, IMG_SIZE, preprocess=preprocess_input)
val_gen = LoveDAGenerator(VAL_IMG_DIR, VAL_MASK_DIR, BATCH_SIZE, IMG_SIZE, preprocess=preprocess_input)

# 6. CALLBACKS
if not os.path.exists('models'): os.makedirs('models')

callbacks = [
    ModelCheckpoint('models/loveda_resnet_hybrid.h5', save_best_only=True, monitor='val_iou_score', mode='max', verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=5, verbose=1),
    EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1)
]

# 7. START TRAINING
print(f"--- Starting Training with {len(train_gen.ids)} images ---")
try:
    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=callbacks
    )
    print("--- SUCCESS: Model saved as models/loveda_resnet_hybrid.h5 ---")
except Exception as e:
    print(f"--- TRAINING FAILED: {str(e)} ---")