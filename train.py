import torch.nn as nn
from data_loader import train_loader, val_loader, test_loader
from sod_model import SODModel
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

def sod_loss(pred, target):
    bce = nn.BCELoss()(pred, target)
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    iou = intersection / (union + 1e-6)
    loss = bce + 0.5 * (1 - iou)
    return loss

def train_one_epoch(model, optimizer, loader):
    model.train()
    total_loss = 0

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        preds = model(images)
        loss = sod_loss(preds, masks)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)

def validate(model, loader):
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)

            preds = model(images)
            loss = sod_loss(preds, masks)
            total_loss += loss.item()

    return total_loss / len(loader)


if __name__ == '__main__':

    model = SODModel().to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_val_loss = float('inf')

    for epoch in range(20):
        train_loss = train_one_epoch(model, optimizer, train_loader)
        val_loss = validate(model, val_loader)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'best.pth')

        print(epoch, train_loss, val_loss)

    torch.save(model.state_dict(), "sod_model.pth")
    print("Model saved")