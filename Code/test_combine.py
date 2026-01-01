import os
import shutil

# Path to your dataset
dataset_path = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\traffic_dataset\final_test_combined_flat"

# List all files in the directory (ignore directories)
all_files = [f for f in os.listdir(dataset_path) if os.path.isfile(os.path.join(dataset_path, f))]

for file in all_files:
    # Extract class ID from the first 5 characters of the filename
    class_id = file[:5]
    
    # Create folder for the class if it doesn't exist
    class_folder = os.path.join(dataset_path, class_id)
    if not os.path.exists(class_folder):
        os.makedirs(class_folder)
    
    # Destination path for the file
    dest_path = os.path.join(class_folder, file)
    
    # Move file only if it doesn't already exist in the folder
    if not os.path.exists(dest_path):
        shutil.move(os.path.join(dataset_path, file), dest_path)

print("All images organized into class ID folders safely. Already moved files are skipped.")
