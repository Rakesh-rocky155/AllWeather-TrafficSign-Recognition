import os
import shutil
import random

# === CONFIG ===
base_dir = r"C:\Users\DELL\OneDrive\Desktop\Major_Project"
datasets = [
    os.path.join(base_dir, "processed_gtsrb"),             # Original
    os.path.join(base_dir, "augmented_results", "sign2fog", "classwise"),
    os.path.join(base_dir, "augmented_results", "sign2rain", "classwise"),
    os.path.join(base_dir, "augmented_results", "sign2night", "classwise")
]
output_dir = os.path.join(base_dir, "final_training_balanced")

def collect_class_images():
    """Collect all images per class across original + augmented datasets."""
    class_dict = {}

    for dataset in datasets:
        for class_id in os.listdir(dataset):
            class_path = os.path.join(dataset, class_id)
            if not os.path.isdir(class_path):
                continue

            images = [
                os.path.join(class_path, f)
                for f in os.listdir(class_path)
                if f.lower().endswith(('.png', '.jpg', '.jpeg'))
            ]

            if class_id not in class_dict:
                class_dict[class_id] = []
            class_dict[class_id].extend(images)

    return class_dict

def balance_and_save(class_dict):
    """Balance classes by undersampling to min count and save to final folder."""
    # Find minimum class size
    min_size = min(len(imgs) for imgs in class_dict.values())
    print(f"📊 Minimum class size across datasets: {min_size}")

    # Remove old output if exists
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    for class_id, images in class_dict.items():
        save_path = os.path.join(output_dir, class_id)
        os.makedirs(save_path, exist_ok=True)

        # Randomly pick min_size images
        selected = random.sample(images, min_size)

        for i, img in enumerate(selected):
            ext = os.path.splitext(img)[1]
            new_name = f"{class_id}_{i}{ext}"
            shutil.copy(img, os.path.join(save_path, new_name))

        print(f"[✅] Class {class_id}: {len(selected)} images saved.")

if __name__ == "__main__":
    class_dict = collect_class_images()
    balance_and_save(class_dict)
    print("\n🎯 Final balanced dataset created at:", output_dir)
