import os
import pandas as pd
from PIL import Image

# === CONFIG ===
test_dir = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\traffic_dataset\final_test_combined_flat"
output_csv = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\traffic_dataset\final_test_augmented_full.csv"

data = []
for f in os.listdir(test_dir):
    if not f.lower().endswith(('.png', '.jpg', '.jpeg')):
        continue

    img_path = os.path.join(test_dir, f)
    img = Image.open(img_path)
    width, height = img.size

    # Parse class id (from filename prefix before "_" or first 5 digits)
    class_id = int(f.split("_")[0]) if "_" in f else int(os.path.splitext(f)[0][:5])

    # ROI = full image
    roi_x1, roi_y1 = 0, 0
    roi_x2, roi_y2 = width - 1, height - 1

    data.append({
        "Width": width,
        "Height": height,
        "Roi.X1": roi_x1,
        "Roi.Y1": roi_y1,
        "Roi.X2": roi_x2,
        "Roi.Y2": roi_y2,
        "ClassId": class_id,
        "Path": f"Test/{f}"
    })

# Save CSV
df = pd.DataFrame(data)
df.to_csv(output_csv, index=False)

print(f"✅ CSV generated with {len(df)} images at: {output_csv}")
print(df.head())
