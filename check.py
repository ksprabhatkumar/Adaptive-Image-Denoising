import cv2
import os
import sys

def load_and_save_image(source_path, dest_folder, output_filename):
    """
    Loads an image from a source path, creates a destination folder if it
    doesn't exist, and saves the image there with robust error handling.

    Args:
        source_path (str): The full path to the source image.
        dest_folder (str): The path to the folder where the image will be saved.
        output_filename (str): The name for the saved image file.
    """
    print(f"--- Starting Image Process ---")
    print(f"Source: '{source_path}'")
    print(f"Destination: '{os.path.join(dest_folder, output_filename)}'")

    try:
        # --- 1. Load the image from the source path ---
        # The cv2.imread() function returns None if the image cannot be read.
        # This is our first and most important check.
        image = cv2.imread(source_path)
        
        if image is None:
            # Raise a specific error if the file doesn't exist, is not an image,
            # or is corrupted.
            raise FileNotFoundError(
                f"Failed to load image. Check if the file exists at '{source_path}' "
                "and that it is a valid, uncorrupted image file."
            )
        
        print("Step 1: Image loaded successfully.")

        # --- 2. Create the destination folder ---
        # os.makedirs() is used because it can create parent directories.
        # `exist_ok=True` prevents an error if the folder already exists.
        os.makedirs(dest_folder, exist_ok=True)
        
        print(f"Step 2: Destination folder '{dest_folder}' is ready.")

        # --- 3. Save the image to the destination ---
        # Construct the full path for the output file.
        destination_path = os.path.join(dest_folder, output_filename)
        
        # cv2.imwrite() returns True on success and False on failure.
        success = cv2.imwrite(destination_path, image)
        
        if not success:
            # Raise an error if saving fails, likely due to permissions.
            raise IOError(
                f"Failed to save image. Check write permissions for the "
                f"destination folder '{dest_folder}' or if the disk is full."
            )
        
        print(f"Step 3: Image successfully saved to '{destination_path}'.")
        print("--- Process Complete ---")

    # --- Catch specific errors and print helpful messages ---
    except FileNotFoundError as e:
        print(f"\n[ERROR] A file-related issue occurred.")
        print(f"Details: {e}")
        sys.exit(1) # Exit with an error code

    except IOError as e:
        print(f"\n[ERROR] An input/output issue occurred during saving.")
        print(f"Details: {e}")
        sys.exit(1)

    except Exception as e:
        # A catch-all for any other unexpected errors.
        print(f"\n[ERROR] An unexpected error occurred.")
        print(f"Details: {e}")
        sys.exit(1)

# This is the main execution block of the script.
if __name__ == "__main__":
    # --- CONFIGURATION ---
    # You can easily change these paths to test different scenarios.
    
    # Scenario 1: A path that should work
    SOURCE_IMAGE = 'data/len_top.jpg'
    
    # Scenario 2: A path to a file that doesn't exist (to test failure)
    # SOURCE_IMAGE = 'data/non_existent_image.jpg'
    
    DESTINATION_FOLDER = 'processed_images'
    OUTPUT_FILENAME = 'saved_lena.png'

    # Run the main function with your configuration
    load_and_save_image(SOURCE_IMAGE, DESTINATION_FOLDER, OUTPUT_FILENAME)