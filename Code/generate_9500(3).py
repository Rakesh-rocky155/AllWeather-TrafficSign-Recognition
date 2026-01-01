import os
import shutil
import subprocess

# === CONFIG ===
pix2pix_path = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\pytorch-CycleGAN-and-pix2pix"
gtsrb_test_dir = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\balanced_gtsrb"  # input GTSRB dataset (0-42 subfolders)
results_base = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\augmented_results"

# Domains (already trained CycleGAN models)
domains = ["sign2fog", "sign2rain", "sign2night"]

# Which epoch checkpoint to use
epoch = "10"

def count_images(dataset_dir):
    """Count total number of images in the dataset."""
    count = 0
    for root, _, files in os.walk(dataset_dir):
        for f in files:
            if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                count += 1
    return count

def generate_images(domain_name, num_images):
    """Run CycleGAN test for a given domain."""
    output_dir = os.path.join(results_base, domain_name, "raw")
    os.makedirs(output_dir, exist_ok=True)

    cmd = [
        "python", "test.py",
        "--dataroot", gtsrb_test_dir,
        "--name", f"{domain_name}_cyclegan",
        "--model", "test",
        "--epoch", str(epoch),
        "--model_suffix", "_A",   
        "--no_dropout",
        "--results_dir", output_dir,
        "--num_test", str(num_images)  
    ]

    print(f"[📸] Generating {domain_name} images for {num_images} files...")
    subprocess.run(cmd, cwd=pix2pix_path, shell=True)

def reorganize_to_classes(domain_name, total_images):
    """Reorganize generated images into GTSRB class structure (0–42)."""
    raw_dir = os.path.join(
        results_base, domain_name, "raw", f"{domain_name}_cyclegan", f"test_{epoch}", "images"
    )
    target_base = os.path.join(results_base, domain_name, "classwise")

    if not os.path.exists(raw_dir):
        print(f"⚠ No raw results found for {domain_name} at {raw_dir}")
        return

    os.makedirs(target_base, exist_ok=True)

    processed = 0
    for root, _, files in os.walk(gtsrb_test_dir):  # walk original GTSRB
        if not files:
            continue
        class_id = os.path.basename(root)
        if not class_id.isdigit():
            continue

        # Create class folder
        class_out = os.path.join(target_base, class_id)
        os.makedirs(class_out, exist_ok=True)

        for f in files:
            if not f.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue

            # Generated CycleGAN filename ends with "_fake.png"
            gen_name = f"{os.path.splitext(f)[0]}_fake.png"
            gen_path = os.path.join(raw_dir, gen_name)

            if os.path.exists(gen_path):
                # Copy into correct class folder with unique suffix
                new_name = f"{os.path.splitext(f)[0]}_{domain_name}.png"
                shutil.copy(gen_path, os.path.join(class_out, new_name))
                processed += 1

                # Show progress every 1000 images
                if processed % 1000 == 0:
                    print(f"[{domain_name}] Processed {processed}/{total_images} images...")

    print(f"[✅] Reorganized {domain_name} images: {processed}/{total_images} done.")

if __name__ == "__main__":
    total_images = count_images(gtsrb_test_dir)  
    print(f"📊 Found {total_images} images in GTSRB dataset.")

    for domain in domains:
        generate_images(domain, total_images)
        reorganize_to_classes(domain, total_images)

    print("\n🎯 All augmented datasets reorganized into 0–42 class folders!")
