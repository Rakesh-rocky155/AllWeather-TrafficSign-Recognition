import os
import cv2
import pandas as pd
from tqdm import tqdm

# === CONFIGURATION ===
csv_path = r"C:\Users\DELL\OneDrive\Desktop\traffic_sign\Train.csv"
img_base_path = r"C:\Users\DELL\OneDrive\Desktop\traffic_sign"
output_dir = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\processed_gtsrb"
image_size = 64

# Read CSV with headers
df = pd.read_csv(csv_path)

# Loop through all rows
for idx, row in tqdm(df.iterrows(), total=len(df)):
    filename = row["Path"]                     # Path is like: Train/20/00020_00000_00000.png
    class_id = str(row["ClassId"]).zfill(5)    # Convert to 00000 format
    img_path = os.path.join(img_base_path, filename)

    # Read image
    img = cv2.imread(img_path)
    if img is None:
        print(f"[❌] Failed to read image: {img_path}")
        continue

    # Crop image using bounding box
    try:
        x1, y1, x2, y2 = int(row["Roi.X1"]), int(row["Roi.Y1"]), int(row["Roi.X2"]), int(row["Roi.Y2"])
        cropped = img[y1:y2, x1:x2]
        if cropped is None or cropped.size == 0:
            print(f"[⚠️] Skipping invalid crop: {filename}")
            continue
    except Exception as e:
        print(f"[⚠️] Cropping error: {filename} - {e}")
        continue

    # Resize to fixed size
    try:
        resized = cv2.resize(cropped, (image_size, image_size))
    except Exception as e:
        print(f"[⚠️] Resize error: {filename} - {e}")
        continue

    # Save to class folder
    class_folder = os.path.join(output_dir, class_id)
    os.makedirs(class_folder, exist_ok=True)

    out_filename = os.path.basename(filename).replace('.ppm', '.png')  # rename if ppm
    save_path = os.path.join(class_folder, out_filename)
    cv2.imwrite(save_path, resized)
