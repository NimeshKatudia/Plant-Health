import cv2
import os
import numpy as np
from PIL import Image
from rembg import remove
import os

# Define paths and parameters
input_folder = "./content 2/Image Data base/Image Data base/Potato Late blight" 
print(os.path.exists(input_folder)) # Change this to your input folder path
output_folder = "./input/Late Blight"  # Custom output folder
max_images = 100
annotation_text = "Late Blight"  # Text to annotate on each image
font_scale = 1.0
font_thickness = 2
alpha = 0.5  # Transparency factor for the annotation background

# Create output folder if it doesn't exist
os.makedirs(output_folder, exist_ok=True)

# List only JPG files starting with "potato_early_blight"
all_files = [f for f in os.listdir(input_folder)
             if f.lower().endswith('.jpg') and f.startswith('Potato_Late_blight')]
all_files.sort()  # Optional: sort the list if needed

processed_count = 0

for file in all_files:
    if processed_count >= max_images:
        break

    image_path = os.path.join(input_folder, file)

    # Load the image using OpenCV
    original_img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if original_img is None:
        print(f"❌ Error: Could not read image {image_path}")
        continue  # Skip this image if loading fails

    print(f"Processing {file} (shape: {original_img.shape})...")

    # Convert from BGR (OpenCV) to RGB (PIL)
    pil_image = Image.fromarray(cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB))

    try:
        # Remove the background using rembg
        no_bg_image = remove(pil_image)
    except Exception as e:
        print(f"❌ Error processing {file}: {e}")
        continue

    # Convert back to OpenCV format (with alpha channel)
    no_bg_cv2 = np.array(no_bg_image)

    # Ensure the image has an alpha channel
    if no_bg_cv2.shape[2] == 3:
        no_bg_cv2 = cv2.cvtColor(no_bg_cv2, cv2.COLOR_RGB2RGBA)

    # Define the font and calculate text size
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_size = cv2.getTextSize(annotation_text, font, font_scale, font_thickness)[0]

    # Set the text position
    text_x = 10
    text_y = text_size[1] + 10

    # Create a transparent overlay for the text background
    overlay = no_bg_cv2.copy()
    cv2.rectangle(overlay, (text_x - 5, text_y - text_size[1] - 5),
                  (text_x + text_size[0] + 5, text_y + 5), (255, 255, 255, int(255 * alpha)), -1)

    # Blend the overlay with the original image
    cv2.addWeighted(overlay, alpha, no_bg_cv2, 1 - alpha, 0, no_bg_cv2)

    # Add the text on top of the rectangle
    cv2.putText(no_bg_cv2, annotation_text, (text_x, text_y), font, font_scale, (0, 255, 0, 255), font_thickness, cv2.LINE_AA)

    # Save the processed image as "1.png", "2.png", etc.
    output_filename = os.path.join(output_folder, f"{processed_count + 1}.png")
    cv2.imwrite(output_filename, cv2.cvtColor(no_bg_cv2, cv2.COLOR_RGBA2BGRA))
    print(f"✅ Saved processed image to {output_filename}")

    processed_count += 1

print(f"🎉 Processing completed! Total images processed: {processed_count}")
