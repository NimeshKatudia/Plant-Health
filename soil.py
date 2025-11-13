import cv2
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.neighbors import KNeighborsRegressor

def extract_average_color(image):
    """Calculates the average BGR color of an image."""
    # Calculate the mean of each channel (Blue, Green, Red) across all pixels
    return np.mean(image, axis=(0, 1))

# --- 1. DATA PREPARATION ---

# Load the new reference image with the square patches
try:
    # This filename must match the new chart image you saved
    ref_image = cv2.imread("soil_chart_squares.jpeg")
    if ref_image is None:
        raise FileNotFoundError
except FileNotFoundError:
    print("Error: 'soil_chart_squares.jpg' not found. Make sure it's in the same directory as the script.")
    exit()

# UPDATED: Soil Water Content (SWC) values to match the new chart (10% to 80%)
swc_values = np.array([10, 20, 30, 40, 50, 60, 70, 80])

# UPDATED: New coordinates [x, y, width, height] for the vertical square patches
# These are specifically tailored to the new 'soil_chart_squares.jpg' layout.
sample_boxes = [
    (649, 241, 360, 100),    # 10%
    (649, 453, 360, 100),   # 20%
    (649, 704, 360, 100),   # 30%
    (649, 932, 360, 100),   # 40%
    (649, 1134, 360, 100),   # 50%
    (649, 1343, 360, 100),   # 60%
    (649, 1575, 360, 100),   # 70%
    (649, 1827, 360, 100),   # 80%
]

# This will store our training data: X is the average color, y is the moisture percentage
X_train_colors = []
y_train_swc = swc_values

print("Segmenting new reference image and extracting color features...")
for i, (x, y, w, h) in enumerate(sample_boxes):
    # Crop the sample from the main image
    sample_img = ref_image[y:y+h, x:x+w]
    # Calculate its average color and add it to our training data
    avg_color = extract_average_color(sample_img)
    X_train_colors.append(avg_color)

X_train_colors = np.array(X_train_colors)
print("Feature extraction complete.")

# --- 2. MODEL TRAINING ---
knn_regressor = KNeighborsRegressor(n_neighbors=2, weights='distance')
knn_regressor.fit(X_train_colors, y_train_swc)
print("K-Nearest Neighbors model trained.")

# --- 3. TEST IMAGE PROCESSING ---
# ❗️ IMPORTANT: Change this filename to match your custom test image
custom_image_path = "test1.jpeg"

# Load your custom image
print(f"Loading custom test image: {custom_image_path}")
test_image = cv2.imread(custom_image_path)

# Check if the image was loaded successfully
if test_image is None:
    print(f"Error: Could not load the image at '{custom_image_path}'.")
    print("Please make sure the file exists and is in the correct directory.")
    exit()

# Extract its average color
test_color = extract_average_color(test_image)

# --- 4. PREDICTION ---
test_color_reshaped = test_color.reshape(1, -1)
predicted_swc = knn_regressor.predict(test_color_reshaped)

print("\n--- PREDICTION RESULTS ---")
print(f"Average BGR color of test image: {np.round(test_color, 2)}")
print(f"Predicted Soil Hydration (SWC): {predicted_swc[0]:.2f}%")

# --- 5. VISUALIZATION ---
print("\nGenerating visualization plot...")
fig = plt.figure(figsize=(14, 7))

# Subplot 1: 3D Scatter plot of the color space
ax = fig.add_subplot(121, projection='3d')
scatter = ax.scatter(X_train_colors[:, 2], X_train_colors[:, 1], X_train_colors[:, 0],
                     c=y_train_swc, cmap='viridis_r', s=100, label='Reference Samples')
ax.scatter(test_color[2], test_color[1], test_color[0],
           c='red', marker='*', s=250, label='Your Test Sample')

ax.set_title('Soil Samples in 3D Color Space (RGB)')
ax.set_xlabel('Red')
ax.set_ylabel('Green')
ax.set_zlabel('Blue')
ax.invert_xaxis()
ax.invert_zaxis()
legend1 = ax.legend(*scatter.legend_elements(), title="SWC (%)")
ax.add_artist(legend1)
ax.legend(loc='upper left')

# Subplot 2: Display the test image and its prediction
ax2 = fig.add_subplot(122)
ax2.imshow(cv2.cvtColor(test_image, cv2.COLOR_BGR2RGB))
ax2.set_title(f"Test Image: '{custom_image_path}'\nPredicted Hydration: {predicted_swc[0]:.2f}%")
ax2.axis('off')

plt.tight_layout()
plt.show()