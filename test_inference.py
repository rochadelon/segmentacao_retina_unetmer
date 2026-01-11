import os
import sys
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image

# Add current dir to path
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from src.config import BEST_MODEL_PATH, INPUT_SHAPE, PASTA_IMG_TESTE
from src.models.unetmer import dice_coef, dice_loss, bce_dice_loss, unetmer_model

def load_model_robust(model_path):
    try:
        # Attempt 1: Full model load
        model = tf.keras.models.load_model(model_path, compile=False, safe_mode=False)
        print("Full model loaded successfully!")
        return model
    except Exception as e:
        print(f"Error loading full model: {e}")
        print("Attempting to build architecture and load weights...")
        try:
            model = unetmer_model(input_size=INPUT_SHAPE)
            model.load_weights(model_path)
            print("Weights loaded successfully!")
            return model
        except Exception as e2:
            print(f"Critical error: Failed to load weights as well: {e2}")
            return None

def test_single_image():
    print(f"Loading model from: {BEST_MODEL_PATH}")
    model = load_model_robust(BEST_MODEL_PATH)
    if model is None:
        print("Failed to initialize model.")
        return

    # Pick an image from test set
    test_images = [f for f in os.listdir(PASTA_IMG_TESTE) if f.endswith('.png')]
    if not test_images:
        print(f"No test images found in {PASTA_IMG_TESTE}")
        return
    
    test_img_path = os.path.join(PASTA_IMG_TESTE, test_images[0])
    print(f"Testing with image: {test_img_path}")

    # Load and preprocess
    image = Image.open(test_img_path)
    image_np = np.array(image)
    
    h, w = INPUT_SHAPE[:2]
    image_resized = cv2.resize(image_np, (w, h))
    image_norm = image_resized.astype(np.float32) / 255.0
    input_tensor = np.expand_dims(image_norm, axis=0)

    # Predict
    print("Running prediction...")
    prediction = model.predict(input_tensor, verbose=0)
    
    mask = prediction[0, :, :, 0]
    print(f"Prediction stats:")
    print(f"  Min: {mask.min():.4f}")
    print(f"  Max: {mask.max():.4f}")
    print(f"  Mean: {mask.mean():.4f}")
    
    # Save results
    output_dir = "test_results"
    os.makedirs(output_dir, exist_ok=True)
    
    # Binary mask
    mask_binary = (mask > 0.5).astype(np.uint8) * 255
    cv2.imwrite(os.path.join(output_dir, "test_mask_binary.png"), mask_binary)
    
    # Heatmap
    heatmap = (mask * 255).astype(np.uint8)
    heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    cv2.imwrite(os.path.join(output_dir, "test_heatmap.png"), heatmap_colored)
    
    # Overlay
    mask_overlay = np.zeros_like(image_resized)
    mask_overlay[:, :, 1] = mask_binary
    overlay = cv2.addWeighted(image_resized, 0.7, mask_overlay, 0.3, 0)
    cv2.imwrite(os.path.join(output_dir, "test_overlay.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    print(f"Results saved to {output_dir}/")

if __name__ == "__main__":
    test_single_image()
