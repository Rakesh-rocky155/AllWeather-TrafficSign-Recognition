import os
import shutil

# === CONFIG ===
clean_test_dir = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\final_test_subset"
scenario_dirs = {
    "fog": r"C:\Users\DELL\OneDrive\Desktop\Major_Project\Test_set_results\sign2fog\classwise",
    "rain": r"C:\Users\DELL\OneDrive\Desktop\Major_Project\Test_set_results\sign2rain\classwise",
    "night": r"C:\Users\DELL\OneDrive\Desktop\Major_Project\Test_set_results\sign2night\classwise"
}
final_test_dir = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\final_test_combined_flat"

# === CLEANUP / CREATE OUTPUT ===
if os.path.exists(final_test_dir):
    shutil.rmtree(final_test_dir)
os.makedirs(final_test_dir, exist_ok=True)

def copy_dataset(src_dir, tag):
    """Copy dataset into one flat folder, keeping classId prefix."""
    for root, _, files in os.walk(src_dir):
        class_id = os.path.basename(root)
        if not class_id.isdigit():
            continue  # skip non-class folders

        counter = 1
        for f in files:
            if not f.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue

            src = os.path.join(root, f)
            name, ext = os.path.splitext(f)

            # Filename format: ClassId_index_tag.png
            dst_name = f"{class_id}_{counter:04d}_{tag}{ext}"
            dst = os.path.join(final_test_dir, dst_name)

            shutil.copy(src, dst)
            counter += 1

    print(f"[✅] Copied {tag} images into one folder.")

# 1. Copy Clean subset
copy_dataset(clean_test_dir, "clean")

# 2. Copy each scenario
for tag, path in scenario_dirs.items():
    copy_dataset(path, tag)

print(f"\n🎯 Final combined test dataset created at: {final_test_dir}")
