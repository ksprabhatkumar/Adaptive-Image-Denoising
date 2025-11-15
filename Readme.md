# Computer Vision - Assignment 2: Adaptive Image Denoising Pipeline

This project implements an adaptive image denoising pipeline as a Python notebook. The system automatically detects the type of noise in an image (Gaussian, Salt & Pepper, or Speckle) and applies an appropriate from-scratch denoising filter to restore the image.

## Implementation Steps

The entire pipeline is implemented from scratch to fulfill the assignment requirements. The process is broken down into the following key steps:

1.  **Noise Generation:**
    *   Functions were created to synthetically add three types of noise to a clean source image:
        *   **Gaussian (Additive):** Implemented by adding values from a normal distribution to each pixel.
        *   **Salt & Pepper (Impulsive):** Implemented by randomly replacing a percentage of pixels with pure black (0) or pure white (255).
        *   **Speckle (Multiplicative):** Implemented by multiplying each pixel value by random noise.

2.  **Denoising Algorithms:**
    *   Two powerful denoising filters were implemented from scratch:
        *   **Median Filter:** Chosen for its robustness against impulsive noise. It works by replacing each pixel with the median value of its local neighborhood, effectively ignoring the extreme outliers of Salt & Pepper noise.
        *   **Non-Local Means (NLM) Filter:** Chosen as the advanced technique for dense, non-impulsive noise. Instead of using a small local window, NLM compares patches across a large search area and averages pixels from a weighted collection of the most similar patches. This provides superior detail preservation compared to a simple Gaussian blur and is highly effective against Gaussian and Speckle noise.

3.  **Performance Evaluation:**
    *   To quantitatively measure the performance of the denoising, two standard metrics were implemented from scratch:
        *   **Peak Signal-to-Noise Ratio (PSNR):** Measures the ratio between the maximum possible power of a signal and the power of corrupting noise. Higher is better.
        *   **Structural Similarity Index (SSIM):** Measures the similarity between two images based on luminance, contrast, and structure. A value closer to 1 indicates a better match.

4.  **Automatic Noise Classifier:**
    *   An intelligent classifier was built to make the pipeline "adaptive." It uses histogram analysis to diagnose the noise type.
    *   The classifier first checks for the unique signature of Salt & Pepper noise: sharp, isolated spikes at the absolute ends (0 and 255) of the histogram.
    *   If this signature is not found, the noise is classified as dense (Gaussian or Speckle), which requires a powerful smoothing filter like NLM. This method is highly effective and avoids being fooled by clipped pixels from high-variance noise.

5.  **The Adaptive Pipeline & Visualization:**
    *   A master function (`adaptive_denoise`) ties the system together. It takes a noisy image, calls the classifier, and then applies the appropriate filter (Median for Salt & Pepper, NLM for everything else).
    *   The pipeline was tested on 9 scenarios (3 noise types x 3 intensity levels).
    *   The final results are presented in a comprehensive comparative grid, which displays the original, noisy, and denoised images, along with their calculated PSNR and SSIM scores.

## Project Structure
Adaptive_Denoising_Assignment/
├── data/
│ └── lena_gray.png
├── output/
│ └── denoising_results_grid.png
├── src/
│ └── Adaptive_Denoising_Assignment.ipynb
├── .gitignore
├── requirements.txt
└── Readme.md


## How to Run the Project

1.  **Setup the Environment:** It is highly recommended to use a virtual environment. Open a terminal in the project's root directory and run:
    ```bash
    # Create and activate a virtual environment
    python3 -m venv venv
    source venv/bin/activate

    # Install the required libraries
    pip install -r requirements.txt
    ```

2.  **Launch Jupyter Notebook:** With the virtual environment active, start Jupyter:
    ```bash
    jupyter notebook
    ```

3.  **Run the Notebook:**
    *   In the browser window that opens, navigate to the `src/` directory.
    *   Open the `Adaptive_Denoising_Assignment.ipynb` file.
    *   Click on the menu `Kernel` > `Restart & Run All` to execute the entire notebook.

4.  **Check the Output:**
    *   The notebook will display all plots inline.
    *   The final comparative grid plot will also be saved to the `output/` directory as `denoising_results_grid.png`.
    *   **Note:** The Non-Local Means filter is computationally intensive. Please be patient as it may take a few minutes to process the images with dense noise.