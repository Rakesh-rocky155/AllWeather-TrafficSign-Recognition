import os
import random
import shutil
import subprocess

# === CONFIG ===
full_trainA_dir = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\processed_gtsrb"  # all processed_gtsrb images
datasets_base = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\datasets"
pix2pix_path = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\pytorch-CycleGAN-and-pix2pix"  # change to your repo path
temp_trainA_limit = 500  # randomly sample this many images

# CycleGAN training parameters
epochs = 20
epochs_decay = 20
load_size = 128
crop_size = 128
batch_size = 1
lr = 0.0001

def prepare_trainA_subset(domain_name):
    """
    Creates a temporary dataset folder with a limited number of TrainA images
    """
    dataset_path = os.path.join(datasets_base, domain_name)
    trainA_path = os.path.join(dataset_path, "trainA")
    
    # Remove old folder if exists
    if os.path.exists(trainA_path):
        shutil.rmtree(trainA_path)
    
    os.makedirs(trainA_path, exist_ok=True)

    # Collect all images from full_trainA_dir
    all_images = []
    for root, _, files in os.walk(full_trainA_dir):
        for f in files:
            if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                all_images.append(os.path.join(root, f))

    # Randomly pick subset
    sampled = random.sample(all_images, temp_trainA_limit)

    # Copy to trainA folder
    for img in sampled:
        shutil.copy(img, trainA_path)

    print(f"[✅] Prepared {len(sampled)} images for trainA in {domain_name}")


def train_cyclegan(domain_name):
    """
    Runs CycleGAN training for the given domain
    """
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
        "--save_epoch_freq", "20"
    ]
    print(f"[🚀] Starting training for {domain_name}...")
    subprocess.run(cmd, cwd=pix2pix_path, shell=True)


if __name__ == "__main__":
    domains = ["sign2fog", "sign2rain", "sign2night"]

    for domain in domains:
        prepare_trainA_subset(domain)
        train_cyclegan(domain)
