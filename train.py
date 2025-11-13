import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader

########################
# 1. DATA PREPARATION
########################

# Define image transformations (resize to 256x256, normalization)
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# Folder with annotated images, each subfolder named after a class
# e.g. ./input/Healthy, ./input/Late Blight, ./input/Early Blight
train_data_dir = './input'

# Create an ImageFolder dataset
train_dataset = datasets.ImageFolder(root=train_data_dir, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)

print("Training class to index mapping:", train_dataset.class_to_idx)

########################
# 2. MODEL DEFINITION
########################

class DeepLabV3_Classifier(nn.Module):
    def __init__(self, num_classes):
        super(DeepLabV3_Classifier, self).__init__()
        # Load DeepLabV3+ with default weights
        self.deeplab = models.segmentation.deeplabv3_resnet50(
            weights=models.segmentation.DeepLabV3_ResNet50_Weights.DEFAULT
        )
        # Replace the segmentation head with a classification head
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),  # (N, 2048, 1, 1)
            nn.Flatten(),                  # (N, 2048)
            nn.Linear(2048, num_classes)   # (N, num_classes)
        )

    def forward(self, x):
        # Extract features from the backbone (returns dict with 'out' key)
        features = self.deeplab.backbone(x)['out']  # shape: (N, 2048, H, W)
        out = self.classifier(features)
        return out

# Instantiate model
num_classes = len(train_dataset.classes)
model = DeepLabV3_Classifier(num_classes)

########################
# 3. TRAINING SETUP
########################

device = torch.device("mps" if torch.cuda.is_available() else "cpu")
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

num_epochs = 1  # Increase if needed
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)  # (N, num_classes)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
    
    avg_loss = running_loss / len(train_loader)
    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}")

########################
# 4. SAVE MODEL
########################

torch.save(model.state_dict(), "potato_leaf_classifier.pth")
print("Training complete. Model saved as 'potato_leaf_classifier.pth'")
