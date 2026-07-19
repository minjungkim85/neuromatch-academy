import torch
import random


class RandomGaussianNoise:
    """Custom augmentation: add Gaussian noise."""

    def __init__(self, std=0.05):
        self.std = std

    def __call__(self, img):
        noise = torch.randn_like(img) * self.std
        return img + noise


class RandomCutout:
    """Custom augmentation: zero out a random square patch."""

    def __init__(self, size=16):
        self.size = size

    def __call__(self, img):
        c, h, w = img.shape
        y = random.randint(0, h - self.size)
        x = random.randint(0, w - self.size)
        img = img.clone()
        img[:, y : y + self.size, x : x + self.size] = 0
        return img
