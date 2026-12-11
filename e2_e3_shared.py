"""Shared definitions from 06_kod_2.ipynb at ffd744d, with E2/E3 progress logging."""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import classification_report, cohen_kappa_score
from torch.utils.data import Dataset


DEVICE = torch.device("cuda")
CLASS_WEIGHTS = (0.41, 1.98, 0.73, 3.79, 2.49)


def get_transforms(split, img_size=224):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    if split == "train":
        return T.Compose([
            T.Resize((img_size, img_size)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            T.ToTensor(),
            T.Normalize(mean, std),
        ])
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])


class APTOSDataset(Dataset):
    def __init__(self, df, img_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.img_dir = Path(img_dir)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        with Image.open(self.img_dir / f"{row.id_code}.png") as source:
            img = source.convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, int(row.diagnosis)


def build_model(arch="resnet18", num_classes=5, pretrained=True):
    weights = "IMAGENET1K_V1" if pretrained else None
    if arch == "resnet18":
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    else:
        raise ValueError(f"Unknown architecture: {arch}")
    return model.to(DEVICE)


def compute_metrics(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    qwk = cohen_kappa_score(y_true, y_pred, weights="quadratic")
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    ref_true = (y_true >= 2).astype(int)
    ref_pred = (y_pred >= 2).astype(int)
    tp = ((ref_pred == 1) & (ref_true == 1)).sum()
    fn = ((ref_pred == 0) & (ref_true == 1)).sum()
    referral_sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return {
        "qwk": round(float(qwk), 4),
        "f1_macro": round(float(report["macro avg"]["f1-score"]), 4),
        "referral_sens": round(float(referral_sens), 4),
    }


def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss, y_true, y_pred = 0.0, [], []
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(imgs), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
        y_true.extend(labels.cpu().numpy())
        # Preserve the second forward pass and its BatchNorm updates from E0.
        y_pred.extend(model(imgs).detach().argmax(1).cpu().numpy())
    return total_loss / len(loader.dataset), y_true, y_pred


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, y_true, y_pred = 0.0, [], []
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        out = model(imgs)
        total_loss += criterion(out, labels).item() * len(labels)
        y_true.extend(labels.cpu().numpy())
        y_pred.extend(out.argmax(1).cpu().numpy())
    return total_loss / len(loader.dataset), y_true, y_pred


def train_model(model, loaders, *, class_weights, checkpoint, log_epoch,
                epochs=15, lr=1e-4, patience=4):
    if class_weights is None:
        class_weights = torch.tensor(CLASS_WEIGHTS, dtype=torch.float32, device=DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_qwk, patience_cnt = -1.0, 0
    history = {"train_loss": [], "val_loss": [], "val_qwk": [], "epoch_seconds": []}
    for epoch in range(1, epochs + 1):
        torch.cuda.synchronize()
        started = perf_counter()
        tr_loss, _, _ = train_one_epoch(model, loaders["train"], criterion, optimizer)
        val_loss, yt, yp = evaluate(model, loaders["val"], criterion)
        metrics = compute_metrics(yt, yp)
        scheduler.step()
        torch.cuda.synchronize()

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["val_qwk"].append(metrics["qwk"])
        history["epoch_seconds"].append(perf_counter() - started)

        if metrics["qwk"] > best_qwk:
            best_qwk = metrics["qwk"]
            temp = checkpoint.with_suffix(".tmp")
            torch.save(model.state_dict(), temp)
            temp.replace(checkpoint)
            patience_cnt = 0
        else:
            patience_cnt += 1
        log_epoch(history, best_qwk)
        if patience_cnt >= patience:
            print(f"Early stop at epoch {epoch}", flush=True)
            break

    return history, best_qwk
