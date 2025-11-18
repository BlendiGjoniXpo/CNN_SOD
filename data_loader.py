from PIL import Image
import os

def resize_dataset(input_base_dir, output_base_dir, size):
    subfolders = ['images', 'images_mask']

    for subfolder in subfolders:
        input_dir = os.path.join(input_base_dir, subfolder)
        output_dir = os.path.join(output_base_dir, subfolder)

        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        for filename in os.listdir(input_dir):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                input_path = os.path.join(input_dir, filename)
                output_path = os.path.join(output_dir, filename)

                try:
                    img = Image.open(input_path)
                    img = img.resize(size, Image.Resampling.LANCZOS)
                    img.save(output_path)
                    print(f"Resized and saved: {filename} to {output_path}")
                except Exception as e:
                    print(f"Failed to resize {filename}: {e}")

# Example usage:
resize_dataset('dataset', 'dataset_resized', (224, 224))
