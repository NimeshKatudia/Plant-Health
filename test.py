import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

########################
# 1. DEFINE TRANSFORMS
########################

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

########################
# 2. MODEL DEFINITION
########################

class DeepLabV3_Classifier(nn.Module):
    def __init__(self, num_classes):
        super(DeepLabV3_Classifier, self).__init__()
        self.deeplab = models.segmentation.deeplabv3_resnet50(
            weights=models.segmentation.DeepLabV3_ResNet50_Weights.DEFAULT
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(2048, num_classes)
        )
    
    def forward(self, x):
        features = self.deeplab.backbone(x)['out']
        out = self.classifier(features)
        return out

########################
# 3. LOAD TRAINED MODEL
########################

# IMPORTANT: the classes must match the order used during training
classes = ["Late Blight", "Early Blight" ,"Healthy"]
num_classes = len(classes)

model = DeepLabV3_Classifier(num_classes)
model.load_state_dict(torch.load("potato_leaf_classifier.pth", map_location=torch.device("cpu")))
model.eval()

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

model = model.to(device)

########################
# 4. INFERENCE ON UNANNOTATED IMAGE
########################

# Path for test image (unannotated)
test_image_path = "./input/4.png"  # adjust if needed

# Load and preprocess the test image
test_image = Image.open(test_image_path).convert("RGB")
test_image = transform(test_image).unsqueeze(0)  # Add batch dimension

test_image = test_image.to(device)
with torch.no_grad():
    outputs = model(test_image)
    _, pred = torch.max(outputs, 1)
    predicted_class = classes[pred.item()]

print(f"4.png belongs to cluster: {predicted_class}")
