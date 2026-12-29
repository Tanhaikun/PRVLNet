"""Residual U-Net encoder, skip connections and decoder blocks."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBatchNorm(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        return F.relu(self.norm(self.conv(x)), inplace=True)


class ResidualConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(out_channels)
        self.shortcut = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, bias=False), nn.BatchNorm2d(out_channels))
        )

    def forward(self, x):
        residual = self.shortcut(x)
        x = F.relu(self.norm1(self.conv1(x)), inplace=True)
        x = self.norm2(self.conv2(x))
        return F.relu(x + residual, inplace=True)


class DownBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.convs = ResidualConvBlock(in_channels, out_channels)

    def forward(self, x):
        return self.convs(self.pool(x))


class PixelLevelModule(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.average = nn.Sequential(nn.Conv2d(channels, channels, 1, bias=False), nn.ReLU(inplace=True))
        self.maximum = nn.Sequential(nn.Conv2d(channels, channels, 1, bias=False), nn.ReLU(inplace=True))
        self.fuse = nn.Sequential(nn.Linear(3, 6), nn.ReLU(inplace=True), nn.Linear(6, 1))

    def forward(self, x):
        average = self.average(x).mean(1, keepdim=True)
        maximum = self.maximum(x).amax(1, keepdim=True)
        weight = self.fuse(torch.cat((average, maximum, average + maximum), 1).permute(0, 2, 3, 1)).permute(
            0, 3, 1, 2
        )
        return (1 + torch.tanh(weight)) * x


class VisualEncoder(nn.Module):
    def __init__(self, in_channels=3, base_channels=64):
        super().__init__()
        self.channels = [base_channels, base_channels * 2, base_channels * 4, base_channels * 8, base_channels * 8]
        self.stem = ConvBatchNorm(in_channels, self.channels[0])
        self.down = nn.ModuleList(
            [DownBlock(self.channels[index], self.channels[index + 1]) for index in range(4)]
        )

    def forward(self, x):
        features = [self.stem(x)]
        for stage in self.down:
            features.append(stage(features[-1]))
        return features


class TextAdapter(nn.Module):
    def __init__(self, input_dim, dim):
        super().__init__()
        self.proj = nn.Identity() if input_dim == dim else nn.Linear(input_dim, dim, bias=False)
        if isinstance(self.proj, nn.Linear):
            nn.init.orthogonal_(self.proj.weight)
        self.norm = nn.LayerNorm(dim)

    def forward(self, text, mask=None):
        if text.ndim != 3:
            raise ValueError(f"text must be [B,L,C], got {tuple(text.shape)}")
        if mask is not None:
            mask = mask.bool()
            if mask.shape != text.shape[:2] or (~mask.any(1)).any():
                raise ValueError("text_mask has an invalid shape or an empty sample")
        text = self.norm(self.proj(text))
        if mask is not None:
            text = text * mask.unsqueeze(-1).to(text.dtype)
        return text


class DecoderBlock(nn.Module):
    def __init__(self, skip_channels, decoder_channels, out_channels):
        super().__init__()
        self.skip_filter = PixelLevelModule(skip_channels)
        self.convs = ResidualConvBlock(skip_channels + decoder_channels, out_channels)

    def forward(self, skip, decoder):
        decoder = F.interpolate(decoder, skip.shape[-2:], mode="nearest")
        return self.convs(torch.cat((self.skip_filter(skip), decoder), 1))
