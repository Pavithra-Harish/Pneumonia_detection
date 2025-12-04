"""
training_showcase.py
--------------------
This self-contained script recreates the exact training pipeline that was
used for the pneumonia detection project, exposing two dedicated entry
points so you can quickly show the ResNet or DenseNet training code to
your guide during the project demo/viva.

Usage (from the project root):
    python training_showcase.py --model resnet
    python training_showcase.py --model densenet

Both commands train with the same preprocessing, weighting, scheduler, and
early-stopping strategy that produced the checkpoints in `models/`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, WeightedRandomSampler, Subset
from torchvision import datasets, transforms

from src.models.densenet_model import PneumoniaDenseNet
from src.models.resnet_model import PneumoniaResNet


@dataclass
class TrainingConfig:
    model_name: str  # "resnet" or "densenet"
    epochs: int = 40
    batch_size: int = 16
    learning_rate: float = 1e-4
    patience: int = 10
    dropout: float = 0.5
    train_dir: str = "data/raw"


def get_transforms() -> Tuple[transforms.Compose, transforms.Compose]:
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomVerticalFlip(0.3),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.3, contrast=0.3,
                               saturation=0.3, hue=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1),
                                scale=(0.9, 1.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    return train_transform, val_transform


def build_model(config: TrainingConfig, num_classes: int = 2) -> nn.Module:
    if config.model_name == "resnet":
        model = PneumoniaResNet(num_classes)
        model.model.fc = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(model.model.fc.in_features, num_classes),
        )
    elif config.model_name == "densenet":
        model = PneumoniaDenseNet(num_classes)
        model.model.classifier = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(model.model.classifier.in_features, num_classes),
        )
    else:
        raise ValueError("model_name must be 'resnet' or 'densenet'")

    return model


def create_weighted_sampler(dataset) -> WeightedRandomSampler:
    labels = [dataset[i][1] for i in range(len(dataset))]
    class_weights = compute_class_weight(
        class_weight="balanced", classes=np.unique(labels), y=labels
    )
    sample_weights = [class_weights[label] for label in labels]
    return WeightedRandomSampler(sample_weights, len(sample_weights))


def validate(model: nn.Module,
             loader: DataLoader,
             criterion,
             device: torch.device) -> Tuple[float, float, float, float, float]:
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()

            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = 100.0 * correct / total
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="binary"
    )
    return val_loss / len(loader), accuracy, precision, recall, f1


def run_training(config: TrainingConfig) -> Dict[str, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_transform, val_transform = get_transforms()

    base_dataset = datasets.ImageFolder(config.train_dir)
    train_size = int(0.8 * len(base_dataset))
    indices = torch.randperm(len(base_dataset)).tolist()
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    train_dataset = Subset(
        datasets.ImageFolder(config.train_dir, transform=train_transform),
        train_indices
    )
    val_dataset = Subset(
        datasets.ImageFolder(config.train_dir, transform=val_transform),
        val_indices
    )

    train_sampler = create_weighted_sampler(train_dataset)
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size,
                              sampler=train_sampler)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size,
                            shuffle=False)

    model = build_model(config).to(device)

    class_weights = torch.tensor([1.0, 2.0]).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(model.parameters(),
                            lr=config.learning_rate,
                            weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    best_acc = 0.0
    patience_counter = 0
    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    model_dir = Path("models")
    model_dir.mkdir(exist_ok=True)
    save_path = model_dir / f"{config.model_name}_pneumonia_showcase.pth"

    for epoch in range(config.epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        train_loss = running_loss / len(train_loader)
        train_acc = 100.0 * correct / total
        val_loss, val_acc, precision, recall, f1 = validate(
            model, val_loader, criterion, device
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(f"[{config.model_name.upper()}] Epoch {epoch + 1}/{config.epochs}")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
        print(f"  Precision:  {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")

        scheduler.step(val_loss)

        if val_acc > best_acc:
            best_acc = val_acc
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "history": history,
            }, save_path)
            print(f"  ✅ Saved improved checkpoint to {save_path}")
        else:
            patience_counter += 1
            if patience_counter >= config.patience:
                print("  🛑 Early stopping triggered.")
                break

    return {"best_val_acc": best_acc, "checkpoint": str(save_path)}


def main():
    parser = argparse.ArgumentParser(description="Showcase ResNet/DenseNet training code.")
    parser.add_argument("--model", choices=["resnet", "densenet"],
                        required=True, help="Which backbone to train.")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=10)
    args = parser.parse_args()

    config = TrainingConfig(
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        patience=args.patience,
    )
    result = run_training(config)
    print(f"Finished training {args.model} → "
          f"best val acc: {result['best_val_acc']:.2f}%, "
          f"checkpoint: {result['checkpoint']}")


if __name__ == "__main__":
    main()

