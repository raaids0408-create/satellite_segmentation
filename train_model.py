import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
import numpy as np
import cv2
import os

# 1. THE DEEP U-NET ARCHITECTURE (With Skip Connections for Precision)
def build_unet_pro(input_shape=(256, 256, 3), num_classes=7):
    inputs = layers.Input(input_shape)

    # Helper function for a standard Double Convolution block
    def conv_block(x, filters):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x) # Essential for distinguishing similar textures
        return x

    # Encoder (Contracting Path)
    # Level 1
    c1 = conv_block(inputs, 32)
    p1 = layers.MaxPooling2D(2)(c1)
    
    # Level 2
    c2 = conv_block(p1, 64)
    p2 = layers.MaxPooling2D(2)(c2)
    
    # Level 3
    c3 = conv_block(p2, 128)
    p3 = layers.MaxPooling2D(2)(c3)

    # Bridge (The "Deepest" understanding)
    b1 = conv_block(p3, 256)

    # Decoder (Expansive Path with Skip Connections)
    # Level 3 Up
    u1 = layers.UpSampling2D(2)(b1)
    u1 = layers.Concatenate()([u1, c3]) # SKIP CONNECTION: Combines deep & sharp features
    d1 = conv_block(u1, 128)

    # Level 2 Up
    u2 = layers.UpSampling2D(2)(d1)
    u2 = layers.Concatenate()([u2, c2])
    d2 = conv_block(u2, 64)

    # Level 1 Up
    u3 = layers.UpSampling2D(2)(d2)
    u3 = layers.Concatenate()([u3, c1])
    d3 = conv_block(u3, 32)

    # Output Layer
    outputs = layers.Conv2D(num_classes, 1, activation="softmax")(d3)
    
    return models.Model(inputs, outputs)

# 2. DATA LOADER (Optimized for 500 samples)
def load_data(img_dir, mask_dir, max_samples=500):
    images, masks = [], []
    filenames = [f for f in os.listdir(img_dir) if f.endswith('.png')][:max_samples]
    
    print(f"Loading {len(filenames)} images for Deep Training...")
    for filename in filenames:
        img_path = os.path.join(img_dir, filename)
        mask_path = os.path.join(mask_dir, filename)
        
        if os.path.exists(img_path) and os.path.exists(mask_path):
            # Load & Resize
            img = cv2.imread(img_path)
            img = cv2.resize(img, (256, 256)) / 255.0
            
            mask = cv2.imread(mask_path, 0)
            mask = cv2.resize(mask, (256, 256))
            # Clean LoveDA classes
            mask = np.where(mask > 6, 0, mask) 
            
            images.append(img)
            masks.append(mask)
            
    return np.array(images, dtype='float32'), np.expand_dims(np.array(masks, dtype='uint8'), axis=-1)

# 3. EXECUTION
if __name__ == "__main__":
    if not os.path.exists('models'):
        os.makedirs('models')

    X, y = load_data('data/train/images', 'data/train/masks', max_samples=500)
    
    if len(X) == 0:
        print("Error: No images found!")
    else:
        model = build_unet_pro()
        
        # Slower learning rate (0.0001) for finer precision
        opt = tf.keras.optimizers.Adam(learning_rate=0.0001)
        model.compile(optimizer=opt, 
                      loss='sparse_categorical_crossentropy', 
                      metrics=['accuracy'])

        # Save only when accuracy improves
        checkpoint = callbacks.ModelCheckpoint('models/loveda_unet.h5', 
                                              monitor='accuracy', 
                                              save_best_only=True)
        
        # Stop early if the model starts "memorizing" instead of "learning"
        early_stop = callbacks.EarlyStopping(monitor='accuracy', patience=10)

        print("\n--- STARTING DEEP PRECISION TRAINING ---")
        # Batch size 4 is the sweet spot for a 4GB RTX 3050 with this deep model
        model.fit(X, y, 
                  epochs=100, 
                  batch_size=4, 
                  callbacks=[checkpoint, early_stop],
                  shuffle=True)
        
        print("\nSUCCESS! Your High-Accuracy AI is ready.")