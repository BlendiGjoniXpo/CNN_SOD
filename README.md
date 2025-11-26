# Salient Object Detection (SOD) Project

This project implements a **Salient Object Detection** system using a CNN encoder-decoder architecture in PyTorch.  
It detects the most visually important object(s) in an image and produces a saliency mask.
The model was trained with the ECSSD dataset. To train, make a directory in the root "dataset",
and "dataset/images", "dataset/images_mask".

## Project Files

- `sod_model.py` – CNN model definition  
- `data_loader.py` – Dataset loading and augmentation  
- `train.py` – Training loop  
- `evaluate.py` – Evaluation metrics and visualization  
- `CNN_demo.ipynb` – Demo notebook to test images locally  
- `sod_model.pth` – Trained model weights  

## Demo

Run the notebook `CNN_demo.ipynb` to:
1. Load a test image  
2. Generate a saliency mask  
3. Show overlay of mask on the original image  

## Dependencies
Create a new environment then run:
```bash
pip install -r requirements.txt
