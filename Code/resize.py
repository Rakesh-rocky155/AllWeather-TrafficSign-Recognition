import os
import cv2

# === CONFIG ===
input_dir = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\final_test_subset"
output_dir = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\final_test_subset_resized"
target_size = (256, 256)

os.makedirs(output_dir, exist_ok=True)

def resize_images(src_folder, dst_folder):
    for root, _, files in os.walk(src_folder):
        rel_path = os.path.relpath(root, src_folder)
        out_subdir = os.path.join(dst_folder, rel_path)
        os.makedirs(out_subdir, exist_ok=True)

        for f in files:
            if not f.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue

            src_path = os.path.join(root, f)
            dst_path = os.path.join(out_subdir, f)

            img = cv2.imread(src_path)
            if img is None:
                print(f"[⚠] Could not read {src_path}")
                continue

            resized = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
            cv2.imwrite(dst_path, resized)

            print(f"[✅] Saved resized {dst_path}")

if __name__ == "__main__":
    resize_images(input_dir, output_dir)
    print(f"\n🎯 All images resized to 256x256 and saved in: {output_dir}")
