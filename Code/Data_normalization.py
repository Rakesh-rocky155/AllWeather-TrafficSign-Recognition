import os
import cv2
from tqdm import tqdm

# === CONFIGURATION ===
input_dir = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\traffic_dataset\final_training_balanced"      # Folder containing original images (and subfolders)
output_dir = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\normalized_gtsrb"

# Walk through all subfolders and files
for root, dirs, files in os.walk(input_dir):
    for file in tqdm(files):
        if file.lower().endswith(('.png', '.jpg', '.jpeg', '.ppm')):
            img_path = os.path.join(root, file)
            img = cv2.imread(img_path)

            if img is None:
                print(f"[❌] Failed to read image: {img_path}")
                continue

            # ✅ Normalize pixel values to [0, 1]
            normalized = img / 255.0

            # Create matching folder structure in output directory
            relative_path = os.path.relpath(root, input_dir)
            save_folder = os.path.join(output_dir, relative_path)
            os.makedirs(save_folder, exist_ok=True)

            # Save normalized image (convert back to uint8 for saving)
            save_path = os.path.join(save_folder, os.path.splitext(file)[0] + ".png")
            cv2.imwrite(save_path, (normalized * 255).astype('uint8'))
