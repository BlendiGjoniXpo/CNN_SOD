import pandas as pd
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
import torch
import os



#Resize all images to a consistent format (128×128 or 224×224).
def resize_dataset(input_base_dir, output_base_dir, size=(224,224)):
    subfolders = ['images', 'images_mask']

    for subfolder in subfolders:
        input_dir = os.path.join(input_base_dir, subfolder)
        output_dir = os.path.join(output_base_dir, subfolder)

        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        for filename in os.listdir(input_dir):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                input_path = os.path.join(input_dir, filename)
                try:
                    img = Image.open(input_path)

                    # Resize
                    img = img.resize(size, resample=Image.Resampling.BILINEAR if subfolder=='images' else Image.Resampling.NEAREST)

                    if subfolder == 'images':
                        img = img.convert("RGB")  # ensure 3 channels
                    else:
                        img = img.convert("L")    # masks grayscale

                    # Save as PNG
                    new_name = os.path.splitext(filename)[0] + ".png"
                    output_path = os.path.join(output_dir, new_name)
                    img.save(output_path, format="PNG")

                    print(f"Resized and saved: {filename} -> {output_path}")
                except Exception as e:
                    print(f"Failed to resize {filename}: {e}")


resize_dataset('dataset', 'dataset_resized', (224, 224))



#Augment the dataset
def augment_image(img, mask):
    augmented_pairs = []

    # 1. Horizontal flip
    img_flip = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    mask_flip = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    augmented_pairs.append((img_flip, mask_flip, "_flip"))

    # 2. Vertical flip
    img_flip_v = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    mask_flip_v = mask.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    augmented_pairs.append((img_flip_v, mask_flip_v, "_flipv"))

    # 3. Rotation +20
    img_rot = img.rotate(20, resample=Image.Resampling.BILINEAR)
    mask_rot = mask.rotate(20, resample=Image.Resampling.NEAREST)
    augmented_pairs.append((img_rot, mask_rot, "_rot20"))

    # 4. Rotation -20
    img_rot2 = img.rotate(-20, resample=Image.Resampling.BILINEAR)
    mask_rot2 = mask.rotate(-20, resample=Image.Resampling.NEAREST)
    augmented_pairs.append((img_rot2, mask_rot2, "_rot-20"))

    # 5. Brightness
    img_bright = ImageEnhance.Brightness(img).enhance(1.3)
    augmented_pairs.append((img_bright, mask, "_brightness"))

    # 6. Contrast
    img_contrast = ImageEnhance.Contrast(img).enhance(1.5)
    augmented_pairs.append((img_contrast, mask, "_contrast"))

    # 7. Gaussian Blur
    img_blur = img.filter(ImageFilter.GaussianBlur(radius=2))
    augmented_pairs.append((img_blur, mask, "_blur"))

    return augmented_pairs


def augment_dataset(input_base_dir, output_base_dir):
    img_dir = os.path.join(input_base_dir, 'images')
    mask_dir = os.path.join(input_base_dir, 'images_mask')

    out_img_dir = os.path.join(output_base_dir, 'images')
    out_mask_dir = os.path.join(output_base_dir, 'images_mask')

    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_mask_dir, exist_ok=True)

    for filename in sorted(os.listdir(img_dir)):
        if not filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue

        img_path = os.path.join(img_dir, filename)
        mask_path = os.path.join(mask_dir, filename)

        img = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')

        img.save(os.path.join(out_img_dir, filename))
        mask.save(os.path.join(out_mask_dir, filename))

        aug_list = augment_image(img, mask)

        for i, (a_img, a_mask, suffix) in enumerate(aug_list):
            new_name = filename.replace(".", f"{suffix}.")
            a_img.save(os.path.join(out_img_dir, new_name))
            a_mask.save(os.path.join(out_mask_dir, new_name))

        print(f"Augmented {filename}")


augment_dataset('dataset_resized', 'dataset_augmented')

# Normalize pixel values (0–1 range).
def load_dataset(directory):
    img_dir = os.path.join(directory, 'images')
    mask_dir = os.path.join(directory, 'images_mask')

    images = []
    masks = []

    for filename in sorted(os.listdir(img_dir)):
        if not filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue

        img_path = os.path.join(img_dir, filename)
        mask_path = os.path.join(mask_dir, filename)

        try:
            img = Image.open(img_path).convert('RGB')
            mask = Image.open(mask_path).convert('L')

            img_array = np.array(img) / 255.0  # shape: (H, W, 3)
            mask_array = (np.array(mask) / 255.0 > 0.5).astype(np.float32)  # shape: (H, W)

            images.append(img_array)
            masks.append(mask_array)

        except Exception as e:
            print(f"Failed to read {filename}: {e}")

    images = np.array(images)
    masks = np.array(masks)

    print(f"Loaded {len(images)} samples. Image shape: {images[0].shape}, Mask shape: {masks[0].shape}")
    return images, masks

# Split into Train (70%), Validation (15%), and Test (15%).
images, masks = load_dataset('dataset_augmented')

X_train, X_val_test, y_train, y_val_test = train_test_split(
    images, masks, test_size=0.3, random_state=0
)

X_val, X_test, y_val, y_test = train_test_split(
    X_val_test, y_val_test, test_size=0.5, random_state=0
)

print(f"Training: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}")

class SODDataset(Dataset):
    def __init__(self, images, masks, transform):
        self.images = images
        self.masks = masks
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx]
        mask = self.masks[idx]

        img = torch.tensor(img, dtype=torch.float32).permute(2,0,1)
        mask = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)

        if self.transform:
            img, mask = self.transform(img, mask)

        return img, mask


train_dataset = SODDataset(X_train, y_train, transform=None)
val_dataset = SODDataset(X_val, y_val, transform=None)
test_dataset = SODDataset(X_test, y_test, transform=None)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=True)