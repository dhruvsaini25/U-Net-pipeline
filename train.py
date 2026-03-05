import torch
import yaml
from glob import glob
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm import tqdm

from model import UNet
from data_loader import NeuronDataset
from losses import BCEDiceLoss


# -----------------------
# Load config
# -----------------------
with open("configs.yaml") as f:
    config = yaml.safe_load(f)

images = sorted(glob(config["data"]["images_path"] + "/*"))
masks = sorted(glob(config["data"]["masks_path"] + "/*"))

print("Total images found:", len(images))
print("Total masks found:", len(masks))

if len(images) == 0:
    raise ValueError("No images found. Check dataset path.")

# -----------------------
# Train / Val split
# -----------------------
train_imgs, val_imgs, train_masks, val_masks = train_test_split(
    images, masks, test_size=0.2, random_state=42
)

train_dataset = NeuronDataset(
    train_imgs,
    train_masks,
    patch_size=config["data"]["patch_size"],
    stride=config["data"]["stride"],
)

val_dataset = NeuronDataset(
    val_imgs,
    val_masks,
    patch_size=config["data"]["patch_size"],
    stride=config["data"]["stride"],
)

train_loader = DataLoader(
    train_dataset,
    batch_size=config["training"]["batch_size"],
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=config["training"]["batch_size"],
    shuffle=False
)

# -----------------------
# Model
# -----------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet().to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["lr"])
criterion = BCEDiceLoss()

# -----------------------
# Training + Validation loop
# -----------------------

best_val_loss = float("inf")

for epoch in range(config["training"]["epochs"]):

    # ---- TRAIN ----
    model.train()
    train_loss = 0

    for imgs, masks in tqdm(train_loader):
        imgs = imgs.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)

    # ---- VALIDATION ----
    model.eval()
    val_loss = 0

    with torch.no_grad():
        for imgs, masks in val_loader:
            imgs = imgs.to(device)
            masks = masks.to(device)

            outputs = model(imgs)
            loss = criterion(outputs, masks)
            val_loss += loss.item()

    val_loss /= len(val_loader)

    print(f"Epoch [{epoch+1}/{config['training']['epochs']}], "
          f"Train Loss: {train_loss:.4f}, "
          f"Val Loss: {val_loss:.4f}")

    # ---- SAVE BEST MODEL ----
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), "best_model.pth")
        print("Best model saved.")