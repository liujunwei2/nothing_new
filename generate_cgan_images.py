import os
import sys
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Dropout, Concatenate, MaxPool2D,
    BatchNormalization, LeakyReLU,
    UpSampling2D, Conv2D
)
from tensorflow.keras.models import Model
from tqdm import tqdm
from PIL import Image

# Resolve project root (this script lives at experiments/main_32x32/)
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))   # up 2 levels
toolkit_dir = os.path.join(project_root, 'toolkit')
sys.path.append(toolkit_dir)

try:
    import simulate
except ImportError:
    print(f"Error: Could not import 'simulate' from {toolkit_dir}.")
    sys.exit(1)

# Paths
cgan_dir = os.path.join(project_root, 'method', 'baseline_cgan')
MODELS_DIR = os.path.join(cgan_dir, "models")
MARKER_PATH = os.path.join(toolkit_dir, "markers_official")
OUTPUT_DIR = os.path.join(current_dir, "results", "cgan_generated")

def build_generator(template_shape=(128, 128, 1), channels=1):
    """Reconstruct the generator model architecture."""
    initializer = tf.keras.initializers.RandomNormal(mean=0.0, stddev=0.02)

    def conv2d(layer_input, filters, f_size=4, bn=True):
        d = Conv2D(filters, kernel_size=f_size, strides=1, padding="same", kernel_initializer=initializer)(layer_input)
        d = LeakyReLU(alpha=0.2)(d)
        if bn:
            d = BatchNormalization(momentum=0.8)(d)
        d = MaxPool2D(padding="same")(d)
        return d

    def deconv2d(layer_input, skip_input, filters, f_size=4, apply_dropout=False):
        u = UpSampling2D(size=2)(layer_input)
        u = Conv2D(filters, kernel_size=f_size, strides=1, padding="same", activation="relu", kernel_initializer=initializer)(u)
        if apply_dropout:
            u = Dropout(0.5)(u)
        u = BatchNormalization(momentum=0.8)(u)
        u = Concatenate()([u, skip_input])
        return u

    d0 = Input(shape=template_shape, name="input_template")
    d1 = conv2d(d0, 32, bn=False)
    d2 = conv2d(d1, 64)
    d3 = conv2d(d2, 128)
    d4 = conv2d(d3, 256)
    d5 = conv2d(d4, 512)

    u5 = deconv2d(d5, d4, 256, apply_dropout=True)
    u6 = deconv2d(u5, d3, 128)
    u7 = UpSampling2D(size=2)(u6)
    out_img = Conv2D(channels, kernel_size=4, strides=1, padding="same", activation="tanh")(u7)

    return Model(d0, out_img, name="generator")

def main():
    # Setup GPU
    physical_devices = tf.config.experimental.list_physical_devices('GPU')
    if len(physical_devices) > 0:
        tf.config.set_visible_devices(physical_devices[0], 'GPU')
        tf.config.experimental.set_memory_growth(physical_devices[0], True)
        print(f"Using GPU: {physical_devices[0]}")
    else:
        print("Using CPU")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load metadata
    metadata_path = os.path.join(current_dir, "results/test_metadata.pkl")
    if not os.path.exists(metadata_path):
        print("Error: Metadata file not found. Run prepare_data.py first.")
        return

    with open(metadata_path, 'rb') as f:
        metadata = pickle.load(f)

    # Load model
    weights_path = os.path.join(MODELS_DIR, "generator_weights_latest.h5")
    if not os.path.exists(weights_path):
        print(f"Error: Weights file not found at {weights_path}")
        return

    generator = build_generator()
    generator.load_weights(weights_path)
    print("Model loaded successfully.")

    print(f"Generating {len(metadata)} images...")
    for idx, row in tqdm(enumerate(metadata), total=len(metadata)):
        # Generate marker
        # Marker path logic: simulate.load_tag expects directory path
        save_path = os.path.join(OUTPUT_DIR, f"{idx+1}.png")
        if os.path.exists(save_path):
            continue

        try:
            marker_raw = simulate.load_tag(
                row['Size'],
                row['MarkerType'],
                row['Id'],
                row['Angle'],
                MARKER_PATH=MARKER_PATH
            ).astype("float32")
        except Exception as e:
            print(f"Error loading marker for index {idx+1}: {e}")
            continue
            
        marker_raw = marker_raw.reshape(128, 128)
        
        # Normalize to [-1, 1] for input
        marker_in = marker_raw.reshape(1, 128, 128, 1) / 127.5 - 1.0
        
        # Inference
        fake_blob = generator(marker_in, training=False).numpy()
        fake_blob = fake_blob.reshape(32, 32)
        
        # Post-process: [-1, 1] -> [0, 255]
        fake_img = (fake_blob + 1.0) * 127.5
        fake_img = fake_img.clip(0, 255).astype(np.uint8)
        
        # Save matches 1.png, 2.png sequence
        save_path = os.path.join(OUTPUT_DIR, f"{idx+1}.png")
        Image.fromarray(fake_img).save(save_path)

    print(f"Generation complete. Images saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
