# src/main.py

import cv2
import matplotlib.pyplot as plt
import os
import numpy as np

# Import all functions from our utility file
from denoiser_utils import (
    add_gaussian_noise,
    add_salt_pepper_noise,
    add_speckle_noise,
    adaptive_denoise,
    calculate_psnr,
)

def run_pipeline():
    """
    Main function to run the entire denoising experiment.
    """
    # --- 1. Setup (Robust Pathing) ---
    try:
        SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
        PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
    except NameError:
        PROJECT_ROOT = os.getcwd()

    # Define paths relative to the project root to ensure they are always correct
    # THIS IS THE CORRECTED LINE - It points to a known-good file with no typos.
    IMAGE_PATH = os.path.join(PROJECT_ROOT, 'data', 'len_top.jpg')
    
    OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'output')
    OUTPUT_FILE = os.path.join(OUTPUT_DIR, 'denoising_results_grid.png')

    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    # --- 2. Load the Original Image ---
    try:
        original_image = cv2.imread(IMAGE_PATH, cv2.IMREAD_GRAYSCALE).astype(np.float64)
        if original_image is None:
            raise FileNotFoundError
        print(f"Successfully loaded image from: {IMAGE_PATH}")
    except (FileNotFoundError, Exception):
        print(f"Error: Could not load image from {IMAGE_PATH}.")
        print(f"Please ensure '{os.path.basename(IMAGE_PATH)}' is in the 'data/' folder and is not corrupted.")
        return

    # --- 3. Define Experiment Parameters ---
    noise_params = {
        "Gaussian": [15, 30, 50],
        "Salt & Pepper": [0.05, 0.15, 0.3],
        "Speckle": [0.2, 0.4, 0.6]
    }
    results = []

    # --- 4. Run Experiments ---
    print("Starting denoising experiments...")
    for noise_name, levels in noise_params.items():
        for level in levels:
            if noise_name == "Gaussian":
                noisy_image = add_gaussian_noise(original_image, level)
                level_str = f"std={level}"
            elif noise_name == "Salt & Pepper":
                noisy_image = add_salt_pepper_noise(original_image, level)
                level_str = f"amount={level}"
            else:
                noisy_image = add_speckle_noise(original_image, level)
                level_str = f"var={level}"
            
            denoised_image, filter_name = adaptive_denoise(noisy_image)
            psnr = calculate_psnr(original_image, denoised_image)
            
            results.append({
                'noise_type': f"{noise_name} ({level_str})",
                'original': original_image, 'noisy': noisy_image, 'denoised': denoised_image,
                'filter': filter_name, 'psnr': psnr
            })
            print(f"  Processed: {noise_name} (Level: {level}) -> Used {filter_name}, PSNR: {psnr:.2f} dB")

    # --- 5. Visualize and Save Results ---
    print("\nGenerating results plot...")
    num_results = len(results)
    fig, axes = plt.subplots(num_results, 3, figsize=(15, 5 * num_results))
    fig.suptitle('Adaptive Image Denoising Results', fontsize=20, y=1.0)
    
    for i, res in enumerate(results):
        axes[i, 0].imshow(res['original'], cmap='gray')
        axes[i, 0].set_title(f"Original\n({res['noise_type']})")
        axes[i, 0].axis('off')
        axes[i, 1].imshow(res['noisy'], cmap='gray')
        axes[i, 1].set_title("Noisy Image")
        axes[i, 1].axis('off')
        axes[i, 2].imshow(res['denoised'], cmap='gray')
        axes[i, 2].set_title(f"Denoised with {res['filter']}\nPSNR: {res['psnr']:.2f} dB")
        axes[i, 2].axis('off')

    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.savefig(OUTPUT_FILE)
    print(f"Success! Results grid saved to: {OUTPUT_FILE}")

if __name__ == "__main__":
    run_pipeline()