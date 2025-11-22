import pandas as pd
import numpy as np
from PIL import Image, ImageEnhance
from sklearn.model_selection import train_test_split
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

    img_flip = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    mask_flip = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    augmented_pairs.append((img_flip, mask_flip, "_flip"))

    img_rot = img.rotate(20, resample=Image.Resampling.BILINEAR)
    mask_rot = mask.rotate(20, resample=Image.Resampling.NEAREST)
    augmented_pairs.append((img_rot, mask_rot, "_rot"))

    enhancer = ImageEnhance.Brightness(img)
    img_bright = enhancer.enhance(1.3)
    augmented_pairs.append((img_bright, mask, "_brightness"))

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
def create_dataframe(directory):
    subfolders = ['images', 'images_mask']
    dataframes= {}

    for subfolder in subfolders:
        input_dir = os.path.join(directory, subfolder)

        image_data = []
        filenames = []

        for filename in sorted(os.listdir(input_dir)):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                input_path = os.path.join(input_dir, filename)

                try:
                    img = Image.open(input_path)
                    img_array = np.asarray(img) / 255.0

                    if subfolder == 'images_mask':
                        img_array = (img_array > 0.5).astype(np.float32)

                    flattened = img_array.flatten()
                    image_data.append(flattened)
                    filenames.append(filename)

                except Exception as e:
                    print(f"Failed to read {filename}: {e}")

        if image_data:
            df = pd.DataFrame(image_data, index=filenames)
            df.columns = [f'pixel_{i}' for i in range(df.shape[1])]
            dataframes[subfolder] = df
            print(f"Created {subfolder} dataframe: {df.shape}")

    return dataframes["images"], dataframes["images_mask"]

images_df, images_mask_df = create_dataframe('dataset_augmented')

print(images_df.head())


# Split into Train (70%), Validation (15%), and Test (15%).
def split_data(images_df, images_mask_df):
    assert images_df.index.equals(images_df.index)

    X_train, X_val_test, y_train, y_val_test = train_test_split(images_df, images_mask_df, test_size=0.3, random_state=0)

    X_val, X_test, y_val, y_test = train_test_split(X_val_test, y_val_test, test_size = 0.5, random_state=0)

    print(f"Total samples: {len(images_df)}")
    print(f"Training set: {len(X_train)} samples ({len(X_train) / len(images_df) * 100:.1f}%)")
    print(f"Validation set: {len(X_val)} samples ({len(X_val) / len(images_df) * 100:.1f}%)")
    print(f"Test set: {len(X_test)} samples ({len(X_test) / len(images_df) * 100:.1f}%)")

    return X_train, X_val, X_test, y_train, y_val, y_test

X_train, X_val, X_test, y_train, y_val, y_test = split_data(images_df, images_mask_df)