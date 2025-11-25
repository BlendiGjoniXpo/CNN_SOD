import torch
import torch.nn as nn
from sod_model import SODModel
from data_loader import test_loader
import numpy as np
import matplotlib.pyplot as plt
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SODModel()
model.load_state_dict(torch.load('sod_model.pth', weights_only=True))
model.to(device)
model.eval()

def evaluate():
    total_iou = 0.0
    total_precision = 0.0
    total_recall = 0.0
    total_f1 = 0.0
    total_mae = 0.0

    batches = 0

    with torch.no_grad():
        for images, masks in test_loader:
            images = images.to(device)
            masks = masks.to(device)
            preds = model(images)

            preds_bin = (preds > 0.5).float()

            # IoU
            intersection = (preds_bin * masks).sum()
            union = (preds_bin + masks).sum() - intersection
            eps = 1e-6
            iou = (intersection + eps) / (union + eps)

            # Precision, Recall
            tp = (preds_bin * masks).sum()
            fp = (preds_bin * (1 - masks)).sum()
            fn = ((1 - preds_bin) * masks).sum()

            precision = (tp + eps) / (tp + fp + eps)
            recall = (tp + eps) / (tp + fn + eps)

            # F1 Score
            f1 = (2 * precision * recall) / (precision + recall + eps)

            # Mean abosulte error
            mae = torch.abs(preds - masks).mean()

            total_iou += iou.item()
            total_precision += precision.item()
            total_recall += recall.item()
            total_f1 += f1.item()
            total_mae += mae.item()

            batches += 1

            visualized = False

            if not visualized:
                os.makedirs("eval_outputs", exist_ok=True)

                img_np = images[0].cpu().permute(1, 2, 0).numpy()
                mask_np = masks[0].cpu().squeeze().numpy()
                pred_np = preds_bin[0].cpu().squeeze().numpy()

                overlay = img_np.copy()
                overlay_mask = np.stack([pred_np] * 3, axis=-1)
                overlay = 0.6 * img_np + 0.4 * overlay_mask
                overlay = np.clip(overlay, 0, 1)

                plt.imsave("eval_outputs/input.png", img_np)
                plt.imsave("eval_outputs/gt_mask.png", mask_np, cmap='gray')
                plt.imsave("eval_outputs/pred_mask.png", pred_np, cmap='gray')
                plt.imsave("eval_outputs/overlay.png", overlay)
                visualized = True

    avg_iou = total_iou / batches
    avg_prec = total_precision / batches
    avg_rec = total_recall / batches
    avg_f1 = total_f1 / batches
    avg_mae = total_mae / batches

    print(f"IoU: {avg_iou:.4f}, Precision: {avg_prec:.4f}, Recall: {avg_rec:.4f}, F1: {avg_f1:.4f}, MAE: {avg_mae:.6f}")


evaluate()

