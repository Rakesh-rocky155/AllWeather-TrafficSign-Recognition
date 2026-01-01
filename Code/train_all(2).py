import os
import random
import shutil
import subprocess

# === CONFIG ===
full_trainA_dir = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\processed_gtsrb"  # all processed_gtsrb images
datasets_base = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\datasets"
pix2pix_path = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\pytorch-CycleGAN-and-pix2pix"
gtsrb_test_dir = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\processed_gtsrb"  # 39k GTSRB images
temp_trainA_limit = 500  # sample size for quick test

# Quick CycleGAN parameters
epochs = 5
epochs_decay = 5
load_size = 128
crop_size = 128
batch_size = 1
lr = 0.0001

def prepare_trainA_subset(domain_name):
    dataset_path = os.path.join(datasets_base, domain_name)
    trainA_path = os.path.join(dataset_path, "trainA")

    # Remove old folder if exists
    if os.path.exists(trainA_path):
        shutil.rmtree(trainA_path)
    os.makedirs(trainA_path, exist_ok=True)

    # Collect all TrainA images
    all_images = [
        os.path.join(root, f)
        for root, _, files in os.walk(full_trainA_dir)
        for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ]

    sampled = random.sample(all_images, temp_trainA_limit)

    for img in sampled:
        shutil.copy(img, trainA_path)

    print(f"[✅] Prepared {len(sampled)} images for trainA in {domain_name}")


def train_cyclegan(domain_name):
    cmd = [
        "python", "train.py",
        "--dataroot", f"{datasets_base}/{domain_name}",
        "--name", f"{domain_name}_cyclegan",
        "--model", "cycle_gan",
        "--n_epochs", str(epochs),
        "--n_epochs_decay", str(epochs_decay),
        "--load_size", str(load_size),
        "--crop_size", str(crop_size),
        "--batch_size", str(batch_size),
        "--lr", str(lr),
        "--save_epoch_freq", "2"  # save more often since it's quick
    ]
    print(f"[🚀] Training {domain_name}...")
    subprocess.run(cmd, cwd=pix2pix_path, shell=True)


def test_cyclegan(domain_name):
    cmd = [
        "python", "test.py",
        "--dataroot", gtsrb_test_dir,
        "--name", f"{domain_name}_cyclegan",
        "--model", "test",
        "--no_dropout"
    ]
    print(f"[📸] Generating images for {domain_name}...")
    subprocess.run(cmd, cwd=pix2pix_path, shell=True)


if __name__ == "__main__":
    # Only train fog and rain
    domains = ["sign2fog", "sign2rain"]

    for domain in domains:
        prepare_trainA_subset(domain)
        train_cyclegan(domain)
        test_cyclegan(domain)

    print("\n🎯 Fog and Rain domains trained & generated!")
