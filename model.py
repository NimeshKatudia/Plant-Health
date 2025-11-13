import cv2
import os
import sys
import numpy as np
from PIL import Image
from rembg import remove

# Create output folder
output_folder = "output"
os.makedirs(output_folder, exist_ok=True)

# Path to image
image_path = "./content/Image Data base/Image Data base/Potato Early blight/potato_early_blight2850.jpg"
# image_path = "./0 (1).jpg"
# Verify image exists
if not os.path.exists(image_path):
    print(f"❌ Error: Image file not found at {image_path}")
    sys.exit(1)

try:
    # Load image
    original_img = cv2.imread(image_path)
    if original_img is None:
        print(f"❌ Error: Could not read image at {image_path}")
        sys.exit(1)

    print("✅ Image loaded successfully")
    print("📏 Image shape:", original_img.shape)

    # Save the original image
    cv2.imwrite(f"{output_folder}/original.jpg", original_img)
    print("💾 Original image saved")

    # Convert OpenCV image (BGR) to PIL image (RGB) for rembg
    pil_image = Image.fromarray(cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB))

    # Remove background
    print("🛠 Removing background...")
    no_bg_image = remove(pil_image)

    # Save the image with background removed
    no_bg_filename = f"{output_folder}/no_bg.png"
    no_bg_image.save(no_bg_filename)
    print(f"✅ Saved background-removed image to {no_bg_filename}")

    # Convert back to OpenCV format for annotation
    no_bg_cv2 = np.array(no_bg_image)
    no_bg_cv2 = cv2.cvtColor(no_bg_cv2, cv2.COLOR_RGB2BGR)  # Convert back to BGR for OpenCV

    # --- Add Annotation ---
    print("✏️ Adding annotation (bounding box)...")

    # Create a bounding box around the whole image (since it's just leaves)
    height, width, _ = original_img.shape
    x1, y1, x2, y2 = 10, 10, width - 10, height - 10  # Small padding for aesthetic

    # Draw bounding box
    annotated_img = no_bg_cv2.copy()
    cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (0, 255, 0), 3)  # Green box

    # Save the annotated image
    annotated_filename = f"{output_folder}/annotated_image.jpg"
    cv2.imwrite(annotated_filename, annotated_img)
    print(f"✅ Saved annotated image to {annotated_filename}")

except Exception as e:
    print(f"❌ Error: {e}")
    sys.exit(1)

print("🎉 Processing completed!")
