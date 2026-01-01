import os
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image

# =======================
# CONFIG
# =======================
model_path = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\traffic_sign_app\models\gtsrb_resnet18_augmented_best.pth"  # update path if needed
device = "cuda" if torch.cuda.is_available() else "cpu"

# =======================
# CLASS LABELS (GTSRB: 43 classes)
# =======================
class_names = {
    0: ("Speed limit (20km/h)", "Limit your speed to 20 km/h"),
    1: ("Speed limit (30km/h)", "Limit your speed to 30 km/h"),
    2: ("Speed limit (50km/h)", "Limit your speed to 50 km/h"),
    3: ("Speed limit (60km/h)", "Limit your speed to 60 km/h"),
    4: ("Speed limit (70km/h)", "Limit your speed to 70 km/h"),
    5: ("Speed limit (80km/h)", "Limit your speed to 80 km/h"),
    6: ("End of speed limit (80km/h)", "Resume normal speed"),
    7: ("Speed limit (100km/h)", "Limit your speed to 100 km/h"),
    8: ("Speed limit (120km/h)", "Limit your speed to 120 km/h"),
    9: ("No passing", "Do not overtake"),
    10: ("No passing for vehicles >3.5 tons", "Heavy vehicles must not overtake"),
    11: ("Right-of-way at intersection", "Yield priority at intersection"),
    12: ("Priority road", "You have right-of-way"),
    13: ("Yield", "Prepare to stop, give way"),
    14: ("Stop", "Full stop required"),
    15: ("No vehicles", "Do not enter"),
    16: ("Vehicles >3.5 tons prohibited", "No entry for heavy vehicles"),
    17: ("No entry", "Do not enter this road"),
    18: ("General caution", "Proceed with caution"),
    19: ("Dangerous curve left", "Slow down, curve to the left ahead"),
    20: ("Dangerous curve right", "Slow down, curve to the right ahead"),
    21: ("Double curve", "Slow down, multiple curves ahead"),
    22: ("Bumpy road", "Drive carefully"),
    23: ("Slippery road", "Reduce speed, drive carefully"),
    24: ("Road narrows on the right", "Be cautious, road gets narrow"),
    25: ("Road work", "Reduce speed, roadwork ahead"),
    26: ("Traffic signals", "Traffic lights ahead"),
    27: ("Pedestrians", "Watch for pedestrians"),
    28: ("Children crossing", "Drive carefully, children ahead"),
    29: ("Bicycles crossing", "Watch for cyclists"),
    30: ("Beware of ice/snow", "Drive carefully, icy road"),
    31: ("Wild animals crossing", "Watch for wild animals"),
    32: ("End of all restrictions", "Resume normal driving"),
    33: ("Turn right ahead", "Prepare to turn right"),
    34: ("Turn left ahead", "Prepare to turn left"),
    35: ("Ahead only", "Proceed straight ahead"),
    36: ("Go straight or right", "Proceed straight or turn right"),
    37: ("Go straight or left", "Proceed straight or turn left"),
    38: ("Keep right", "Stay on the right side"),
    39: ("Keep left", "Stay on the left side"),
    40: ("Roundabout mandatory", "Roundabout ahead"),
    41: ("End of no passing", "Overtaking allowed"),
    42: ("End of no passing for >3.5 tons", "Overtaking allowed for heavy vehicles"),
}

# =======================
# TRANSFORM (same as training)
# =======================
transform = transforms.Compose([
    transforms.Resize((64, 64)),   # use same size as training
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5],
                         std=[0.5, 0.5, 0.5])
])

# =======================
# LOAD MODEL
# =======================
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(model.fc.in_features, 43)  # 43 classes
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# =======================
# PREDICT FUNCTION
# =======================
def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")
    img_tensor = transform(image).unsqueeze(0).to(device)  # add batch dimension

    with torch.no_grad():
        outputs = model(img_tensor)
        _, predicted = torch.max(outputs, 1)
        class_id = predicted.item()
        class_name, meaning = class_names.get(class_id, ("Unknown", "No description"))

    print(f"🛑 Predicted Class ID: {class_id}")
    print(f"🚦 Traffic Sign: {class_name}")
    print(f"ℹ️ Meaning: {meaning}")

    return class_id, class_name, meaning

# =======================
# TEST EXAMPLE
# =======================
if __name__ == "__main__":
    test_image = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\traffic_dataset\final_test_combined_flat\00000\00000_0001_fog.png"  # change this path
    predict_image(test_image)
