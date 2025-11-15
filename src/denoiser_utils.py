# src/denoiser_utils.py

import numpy as np
from math import log10, sqrt

# --- Noise Generation Functions ---

def add_gaussian_noise(image, std_dev):
    """Adds Gaussian noise to an image."""
    noise = np.random.normal(0, std_dev, image.shape)
    noisy_image = image + noise
    return np.clip(noisy_image, 0, 255)

def add_salt_pepper_noise(image, amount):
    """Adds Salt & Pepper noise to an image."""
    noisy_image = np.copy(image)
    num_salt = np.ceil(amount * image.size * 0.5)
    coords = [np.random.randint(0, i - 1, int(num_salt)) for i in image.shape]
    noisy_image[tuple(coords)] = 255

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
    """Applies a Median Filter from scratch."""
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
    """Applies a Gaussian Filter from scratch."""
    # 1. Create the Gaussian kernel
    kernel = np.zeros((kernel_size, kernel_size))
    center = kernel_size // 2
    for i in range(kernel_size):
        for j in range(kernel_size):
            x, y = i - center, j - center
            kernel[i, j] = (1 / (2 * np.pi * sigma**2)) * np.exp(-(x**2 + y**2) / (2 * sigma**2))
    kernel = kernel / np.sum(kernel) # Normalize

    # 2. Convolve the image with the kernel
    h, w = image.shape
    pad = kernel_size // 2
    padded_image = np.pad(image, pad, mode='edge')
    denoised_image = np.zeros_like(image)

    for i in range(h):
        for j in range(w):
            neighborhood = padded_image[i:i+kernel_size, j:j+kernel_size]
            denoised_image[i, j] = np.sum(neighborhood * kernel)
            
    return denoised_image

# --- Evaluation Metric ---

def calculate_psnr(original, denoised):
    """Calculates the Peak Signal-to-Noise Ratio."""
    mse = np.mean((original - denoised) ** 2)
    if mse == 0:
        return float('inf')
    max_pixel = 255.0
    psnr = 20 * log10(max_pixel / sqrt(mse))
    return psnr

# --- Automatic Noise Classifier & Pipeline ---

def detect_noise_type(image):
    """Detects noise type based on simple heuristics."""
    sp_pixels = np.sum((image == 0) | (image == 255))
    sp_ratio = sp_pixels / image.size
    
    if sp_ratio > 0.02:
        return "salt_pepper"
    else:
        return "gaussian_or_speckle"

def adaptive_denoise(noisy_image):
    """
    Detects the noise type and applies the appropriate filter.
    Returns the denoised image and the name of the filter used.
    """
    noise_type = detect_noise_type(noisy_image)
    
    if noise_type == "salt_pepper":
        denoised_image = median_filter(noisy_image, kernel_size=3)
        filter_used = "Median Filter"
    else: # "gaussian_or_speckle"
        denoised_image = gaussian_filter(noisy_image, kernel_size=5, sigma=1.5)
        filter_used = "Gaussian Filter"
        
    return denoised_image, filter_used