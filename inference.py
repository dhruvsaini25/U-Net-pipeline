import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from glob import glob
import yaml

from model import UNet


# Load config
with open("configs.yaml") as f:
    config = yaml.safe_load(f)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
model = UNet().to(device)
model.load_state_dict(torch.load("best_model.pth"))
model.eval()

# Load 3 images
images = sorted(glob(config["data"]["images_path"] + "/*"))[:3]
masks = sorted(glob(config["data"]["masks_path"] + "/*"))[:3]

for img_path, mask_path in zip(images, masks):

    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_norm = img.astype(np.float32) / 255.0
    img_tensor = torch.tensor(np.transpose(img_norm, (2,0,1))).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img_tensor)
        pred = torch.sigmoid(output)
        pred = (pred > 0.5).float()

    pred_mask = pred.cpu().numpy()[0,0]

    gt_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    gt_mask = gt_mask / 255.0

    # Plot
    fig, ax = plt.subplots(1,3, figsize=(15,5))
    ax[0].imshow(img)
    ax[0].set_title("Original")

    ax[1].imshow(gt_mask, cmap="gray")
    ax[1].set_title("Ground Truth")

    ax[2].imshow(pred_mask, cmap="gray")
    ax[2].set_title("Prediction")

    plt.show()