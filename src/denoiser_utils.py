# src/denoiser_utils.py

import numpy as np
from math import log10, sqrt

# --- Noise Generation Functions (From Scratch) ---

def add_gaussian_noise(image, std_dev):
    """Adds Gaussian noise to an image."""
    noise = np.random.normal(0, std_dev, image.shape)
    noisy_image = image + noise
    return np.clip(noisy_image, 0, 255)

def add_salt_pepper_noise(image, amount):
    """Adds Salt & Pepper noise to an image."""
    noisy_image = np.copy(image)
    # Salt
    num_salt = np.ceil(amount * image.size * 0.5)
    coords = [np.random.randint(0, i - 1, int(num_salt)) for i in image.shape]
    noisy_image[tuple(coords)] = 255
    # Pepper
    num_pepper = np.ceil(amount * image.size * 0.5)
    coords = [np.random.randint(0, i - 1, int(num_pepper)) for i in image.shape]
    noisy_image[tuple(coords)] = 0
    return noisy_image

def add_speckle_noise(image, variance):
    """Adds Speckle (multiplicative) noise to an image."""
    noise = np.random.randn(*image.shape) * variance
    noisy_image = image + image * noise
    return np.clip(noisy_image, 0, 255)

# --- Denoising Algorithms (From Scratch) ---

def median_filter(image, kernel_size=3):
    """Applies a Median Filter from scratch. Ideal for Salt & Pepper noise."""
    h, w = image.shape
    pad = kernel_size // 2
    padded_image = np.pad(image, pad, mode='edge')
    denoised_image = np.zeros_like(image)
    
    for i in range(h):
        for j in range(w):
            neighborhood = padded_image[i:i+kernel_size, j:j+kernel_size]
            denoised_image[i, j] = np.median(neighborhood)
            
    return denoised_image

def gaussian_filter(image, kernel_size=5, sigma=1.5):
    """Applies a Gaussian Filter from scratch. A simple smoothing filter."""
    kernel = np.zeros((kernel_size, kernel_size))
    center = kernel_size // 2
    for i in range(kernel_size):
        for j in range(kernel_size):
            x, y = i - center, j - center
            kernel[i, j] = (1 / (2 * np.pi * sigma**2)) * np.exp(-(x**2 + y**2) / (2 * sigma**2))
    kernel = kernel / np.sum(kernel)

    h, w = image.shape
    pad = kernel_size // 2
    padded_image = np.pad(image, pad, mode='edge')
    denoised_image = np.zeros_like(image)

    for i in range(h):
        for j in range(w):
            neighborhood = padded_image[i:i+kernel_size, j:j+kernel_size]
            denoised_image[i, j] = np.sum(neighborhood * kernel)
            
    return denoised_image

def non_local_means_filter(image, search_window=21, patch_size=7, h=20.0):
    """
    Implements a Non-Local Means filter from scratch. Computationally intensive
    but very effective for dense noise while preserving details.
    """
    h_squared = h * h
    pad_width = search_window // 2
    patch_pad = patch_size // 2
    
    padded_image = np.pad(image, pad_width, mode='reflect')
    denoised_image = np.zeros_like(image)

    print("  Applying Non-Local Means Filter (this may take a while)...")
    
    rows, cols = image.shape
    # Iterate through each pixel of the original image dimensions
    for r in range(rows):
        for c in range(cols):
            # Get the central patch coordinates in the padded image
            r_padded, c_padded = r + pad_width, c + pad_width
            patch_center = padded_image[r_padded - patch_pad : r_padded + patch_pad + 1, 
                                        c_padded - patch_pad : c_padded + patch_pad + 1]
            
            total_weight = 0.0
            pixel_sum = 0.0

            # Iterate through the search window
            for sr_offset in range(-pad_width, pad_width - patch_size + 1):
                for sc_offset in range(-pad_width, pad_width - patch_size + 1):
                    sr = r_padded + sr_offset
                    sc = c_padded + sc_offset
                    
                    patch_compare = padded_image[sr : sr + patch_size, sc : sc + patch_size]
                    
                    distance_sq = np.sum((patch_center - patch_compare) ** 2)
                    weight = np.exp(-distance_sq / h_squared)
                    
                    total_weight += weight
                    pixel_sum += weight * padded_image[sr + patch_pad, sc + patch_pad]
            
            denoised_image[r, c] = pixel_sum / total_weight
            
    return denoised_image

# --- Evaluation Metric (From Scratch) ---

def calculate_psnr(original, denoised):
    """Calculates the Peak Signal-to-Noise Ratio."""
    mse = np.mean((original - denoised) ** 2)
    if mse == 0:
        return float('inf')
    max_pixel = 255.0
    psnr = 20 * log10(max_pixel / sqrt(mse))
    return psnr

# --- The "Intelligent" Pipeline Components ---

def detect_noise_type(image):
    """
    Detects noise type using more robust histogram analysis to avoid being
    fooled by high-variance noise.
    """
    hist, _ = np.histogram(image.flatten(), bins=256, range=[0, 256])
    
    peak_0 = hist[0]
    peak_255 = hist[255]
    neighbor_1 = hist[1] if len(hist) > 1 else 0
    neighbor_254 = hist[254] if len(hist) > 254 else 0

    sp_ratio = (peak_0 + peak_255) / image.size
    
    # Heuristic: Check for isolated, sharp spikes at the histogram ends.
    # The spikes must be significantly larger than their immediate neighbors.
    is_spiky = peak_0 > (neighbor_1 * 2) and peak_255 > (neighbor_254 * 2)
    
    if sp_ratio > 0.01 and sp_ratio < 0.4 and is_spiky:
        return "salt_pepper"
    else:
        return "gaussian_or_speckle"

def adaptive_denoise(noisy_image):
    """
    Detects the noise type and applies the best corresponding filter.
    Uses Non-Local Means for dense noise for superior results.
    """
    noise_type = detect_noise_type(noisy_image)
    
    if noise_type == "salt_pepper":
        print("  Noise detected as Salt & Pepper. Applying Median Filter.")
        denoised_image = median_filter(noisy_image, kernel_size=3)
        filter_used = "Median Filter"
    else: # "gaussian_or_speckle"
        print("  Noise detected as Gaussian/Speckle. Applying Non-Local Means.")
        # Use the powerful but slow Non-Local Means filter for dense noise.
        # A higher 'h' value provides stronger denoising.
        denoised_image = non_local_means_filter(noisy_image, search_window=21, patch_size=7, h=25.0)
        filter_used = "Non-Local Means"
        
    return denoised_image, filter_used