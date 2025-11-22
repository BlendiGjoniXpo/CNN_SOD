import torch.nn as nn

class SODModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.enc1 = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.dec1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec2 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec3 = nn.ConvTranspose2d(16, 8, 2, stride=2)

        self.out = nn.Conv2d(8, 1, kernel_size=1)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.enc1(x)
        x = self.enc2(x)
        x = self.enc3(x)

        x = self.dec1(x)
        x = self.dec2(x)
        x = self.dec3(x)

        x = self.out(x)

        x = self.sigmoid(x)

        return x
