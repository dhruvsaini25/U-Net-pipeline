import os
import cv2
import yaml
import numpy as np
from glob import glob
from torch.utils.data import Dataset
import torch

def extract_patches(img, mask, patch_size=256, stride=128):
    img_patches = []
    mask_patches = []

    h, w = img.shape[:2]

    for i in range(0, h - patch_size + 1, stride):
        for j in range(0, w - patch_size + 1, stride):
            img_patch = img[i:i+patch_size, j:j+patch_size]
            mask_patch = mask[i:i+patch_size, j:j+patch_size]

            img_patches.append(img_patch)
            mask_patches.append(mask_patch)

    return img_patches, mask_patches


class NeuronDataset(Dataset):
    def __init__(self, image_paths, mask_paths, patch_size=256, stride=128, transform=None):
        self.transform = transform
        self.patches = []

        for img_path, mask_path in zip(image_paths, mask_paths):
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            mask = mask / 255.0

            img_patches, mask_patches = extract_patches(
                img, mask, patch_size, stride
            )

            for i in range(len(img_patches)):
                self.patches.append((img_patches[i], mask_patches[i]))

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        img, mask = self.patches[idx]

        img = img.astype(np.float32) / 255.0
        mask = mask.astype(np.float32)

        img = np.transpose(img, (2, 0, 1))
        mask = np.expand_dims(mask, axis=0)

        return torch.tensor(img), torch.tensor(mask)