import os
import cv2
import numpy as np
from rembg import remove
from PIL import Image
import torch
import torchvision
from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights
import warnings

def main():
    # Suppress warnings
    warnings.filterwarnings("ignore")
    
    try:
        # Paths and parameters
        input_image_path = "plant.jpg"
        output_folder = "./detected_leaves"
        os.makedirs(output_folder, exist_ok=True)

        if not os.path.exists(input_image_path):
            print(f"Error: Input image {input_image_path} not found")
            return

        print("Loading DeepLabV3 model...")
        # Set number of CPU threads to avoid potential threading issues
        torch.set_num_threads(1)
        
        # Load DeepLabV3 model with the recommended weights
        weights = DeepLabV3_ResNet50_Weights.DEFAULT
        model = deeplabv3_resnet50(weights=weights)
        model.eval()
        model.to("cpu")
        
        # Load and preprocess image
        img = cv2.imread(input_image_path)
        if img is None:
            print(f"Failed to read image: {input_image_path}")
            return
            
        # Convert to RGB for PIL
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        
        # Preprocess image for DeepLabV3 using the weights transform (if available)
        preprocess = weights.transforms()
        input_tensor = preprocess(pil_img).unsqueeze(0)
        
        print("Running DeepLabV3 segmentation...")
        # Run inference
        with torch.no_grad():
            output = model(input_tensor)['out'][0]
        
        # Get segmentation mask (focusing on plant-like classes)
        output_predictions = output.argmax(0).byte().cpu().numpy()
        
        # Create a binary mask for potential plant segments (adjust classes as needed)
        plant_classes = [3, 7, 21]  # Example classes that might contain plants
        plant_mask = np.zeros_like(output_predictions, dtype=np.uint8)
        for cls in plant_classes:
            plant_mask = np.logical_or(plant_mask, output_predictions == cls)
        plant_mask = plant_mask.astype(np.uint8) * 255
        
        # Find contours in the mask
        contours, _ = cv2.findContours(plant_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        leaf_count = 0
        # Process each contour as a potential leaf
        for contour in contours:
            # Filter small contours
            if cv2.contourArea(contour) < 500:  # Adjust threshold as needed
                continue
                
            # Get bounding box
            x, y, w, h = cv2.boundingRect(contour)
            
            # Extract the region
            crop = img[y:y+h, x:x+w].copy()
            if crop.size == 0:
                continue
                
            # Create mask for this contour
            mask = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)
            cv2.drawContours(mask, [contour], 0, 255, -1)
            mask_crop = mask[y:y+h, x:x+w]
            
            # Apply mask to the crop
            crop_masked = cv2.bitwise_and(crop, crop, mask=mask_crop)
            
            # Convert crop to a PIL image (RGB)
            crop_pil = Image.fromarray(cv2.cvtColor(crop_masked, cv2.COLOR_BGR2RGB))
            
            try:
                # Remove background using rembg
                crop_no_bg = remove(crop_pil)
            except Exception as e:
                print(f"Error removing background for leaf {leaf_count+1}: {e}")
                continue

            output_filename = os.path.join(output_folder, f"leaf_{leaf_count+1}.png")
            crop_no_bg.save(output_filename)
            print(f"Saved leaf {leaf_count+1} to {output_filename}")
            leaf_count += 1

        print(f"Processing completed. {leaf_count} leaves extracted.")

    except Exception as e:
        print(f"Error during processing: {e}")
        import traceback
        traceback.print_exc()
        return

if __name__ == "__main__":
    main()
