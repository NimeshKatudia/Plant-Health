import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from PIL import Image

# Force matplotlib to show plots
import matplotlib
matplotlib.use('TkAgg')  # Try this backend

print("Starting cluster visualization...")

########################
# 1. DEFINE TRANSFORMS AND MODEL
########################

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

class DeepLabV3_FeatureExtractor(nn.Module):
    def __init__(self, num_classes):
        super(DeepLabV3_FeatureExtractor, self).__init__()
        self.deeplab = models.segmentation.deeplabv3_resnet50(
            weights=models.segmentation.DeepLabV3_ResNet50_Weights.DEFAULT
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(2048, num_classes)
        )
    
    def extract_features(self, x):
        features = self.deeplab.backbone(x)['out']
        pooled = nn.AdaptiveAvgPool2d((1, 1))(features)
        return torch.flatten(pooled, 1)
        
    def forward(self, x):
        features = self.deeplab.backbone(x)['out']
        return self.classifier(features)

########################
# 2. LOAD MODEL AND DATA
########################

# Define classes
class_names = ["Early Blight", "Healthy", "Late Blight"]
num_classes = len(class_names)

print("Loading model...")
model = DeepLabV3_FeatureExtractor(num_classes)
model.load_state_dict(torch.load("potato_leaf_classifier.pth", map_location=torch.device("cpu")))
model.eval()

print("Loading dataset...")
# Only use a sample of images to speed up the process
max_images_per_class = 20  # Limit to speed up processing

# Load limited data from each class
data_dir = './input'
X_train = []
y_train = []

# Collect sample images from each class folder
for class_idx, class_name in enumerate(class_names):
    class_dir = os.path.join(data_dir, class_name)
    if not os.path.isdir(class_dir):
        print(f"Warning: Class directory not found: {class_dir}")
        continue
        
    files = [f for f in os.listdir(class_dir) 
             if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    # Take only a subset of files
    sample_files = files[:max_images_per_class]
    print(f"Using {len(sample_files)} images from class {class_name}")
    
    for file in sample_files:
        try:
            # Load and transform image
            img_path = os.path.join(class_dir, file)
            img = Image.open(img_path).convert('RGB')
            tensor = transform(img).unsqueeze(0)  # Add batch dimension
            
            # Extract features
            with torch.no_grad():
                features = model.extract_features(tensor)
            
            # Store features and label
            X_train.append(features.numpy().flatten())
            y_train.append(class_idx)
        except Exception as e:
            print(f"Error processing {img_path}: {e}")

# Convert to numpy arrays
X_train = np.array(X_train)
y_train = np.array(y_train)

print(f"Collected features for {len(X_train)} training images")

########################
# 3. PROCESS TEST IMAGE
########################

# Load test image
test_image_path = "./input/4.png"
print(f"Processing test image: {test_image_path}")

try:
    test_img = Image.open(test_image_path).convert('RGB')
    test_tensor = transform(test_img).unsqueeze(0)
    
    # Extract features
    with torch.no_grad():
        test_features = model.extract_features(test_tensor)
        
        # Get prediction
        outputs = model(test_tensor)
        _, predicted = torch.max(outputs, 1)
        predicted_class = class_names[predicted.item()]
        
    test_features = test_features.numpy().flatten()
    print(f"Test image predicted as: {predicted_class}")
except Exception as e:
    print(f"Error processing test image: {e}")
    exit(1)

########################
# 4. DIMENSIONALITY REDUCTION
########################

# Combine test features with training features
all_features = np.vstack([X_train, test_features.reshape(1, -1)])

# Apply PCA (reduce to 50 dimensions first)
print("Applying PCA...")
pca = PCA(n_components=min(50, all_features.shape[0], all_features.shape[1]))
features_pca = pca.fit_transform(all_features)
print("PCA done!")

# Apply t-SNE
print("Applying t-SNE...")
tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(y_train)))
features_tsne = tsne.fit_transform(features_pca)
print("t-SNE done!")

# Split back into training and test
train_tsne = features_tsne[:-1]  # All except last
test_tsne = features_tsne[-1]    # Just the last one (test image)

########################
# 5. CREATE PLOT
########################

print("Creating plot...")
plt.figure(figsize=(10, 8))

# Colors and markers for each class
colors = ['#ff9999', '#66b3ff', '#99ff99']
markers = ['o', 's', '^']

# Plot each class
for i, class_name in enumerate(class_names):
    # Find points belonging to this class
    idx = np.where(y_train == i)[0]
    if len(idx) > 0:
        plt.scatter(
            train_tsne[idx, 0], train_tsne[idx, 1],
            c=colors[i], 
            marker=markers[i],
            label=class_name,
            alpha=0.7
        )

# Plot test image as black dot
plt.scatter(
    test_tsne[0], test_tsne[1],
    c='black', 
    s=100,  # Larger size
    marker='*',
    label=f'Test Image (4.png): {predicted_class}'
)

plt.title('Potato Leaf Disease Clusters', fontsize=16)
plt.xlabel('t-SNE Feature 1')
plt.ylabel('t-SNE Feature 2')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)

# Save the figure
plt.savefig('potato_clusters.png', dpi=300, bbox_inches='tight')
print("Plot saved as potato_clusters.png")

# Show the plot
plt.tight_layout()
plt.show(block=True)

print("Visualization complete!")