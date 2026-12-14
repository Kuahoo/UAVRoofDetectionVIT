"""From-scratch U-Net built from double-convolution blocks."""

import torch
import torch.nn as nn

class DoubleConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels=3, n_classes=6, base=32, depth=4):
        super().__init__()
        ch_Level = []
        for i in range(depth + 1):
            ch_Level.append(base * (2 ** i))
        self.depth = depth
        self.inc = DoubleConvBlock(in_channels, ch_Level[0])
        self.pool = nn.MaxPool2d(2) # Divides the Height and Width in half
        downs = []
        for i in range(depth): # Down the U shape
            downs.append(DoubleConvBlock(ch_Level[i], ch_Level[i + 1]))
        self.downs = nn.ModuleList(downs)
        ups = []
        for i in range(depth - 1, -1, -1): # Up the U shape
            ups.append(nn.ConvTranspose2d(ch_Level[i + 1], ch_Level[i], 2, 2))
        self.ups = nn.ModuleList(ups)
        up_convs = []
        for i in range(depth - 1, -1, -1):
            up_convs.append(DoubleConvBlock(ch_Level[i] * 2, ch_Level[i]))
        self.up_convs = nn.ModuleList(up_convs)
        self.outc = nn.Conv2d(ch_Level[0], n_classes, 1)





    def forward(self, x):
        div = 2 ** self.depth
        assert x.shape[-1] % div == 0 and x.shape[-2] % div == 0, f"H and W must be divisible by {div}"
        x = self.inc(x)
        skips = [x]
        for down in self.downs:
            x = down(self.pool(x))
            skips.append(x)
        skips.pop()                                             # deepest map is x itself, not a skip
        for up, conv in zip(self.ups, self.up_convs):
            x = up(x)
            x = conv(torch.cat([skips.pop(), x], dim=1))
        return self.outc(x)
