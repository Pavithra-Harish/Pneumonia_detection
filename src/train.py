import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, WeightedRandomSampler
from torchvision import datasets, transforms
import argparse
import numpy as np
from sklearn.utils.class_weight import compute_class_weight

from models.resnet_model import PneumoniaResNet
from models.densenet_model import PneumoniaDenseNet

# -----------------------------
# Step 1: Enhanced Data Augmentation
# -----------------------------
def get_transforms():
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform

# -----------------------------
# Step 2: Enhanced Model Selection
# -----------------------------
def get_model(model_name, num_classes=2, dropout_rate=0.5):
    if model_name == "resnet":
        model = PneumoniaResNet(num_classes)
        # Add dropout to ResNet
        if hasattr(model.model, 'fc'):
            model.model.fc = nn.Sequential(
                nn.Dropout(dropout_rate),
                nn.Linear(model.model.fc.in_features, num_classes)
            )
    elif model_name == "densenet":
        model = PneumoniaDenseNet(num_classes)
        # Add dropout to DenseNet
        if hasattr(model.model, 'classifier'):
            model.model.classifier = nn.Sequential(
                nn.Dropout(dropout_rate),
                nn.Linear(model.model.classifier.in_features, num_classes)
            )
    else:
        raise ValueError("Model must be either 'resnet' or 'densenet'")
    return model

# -----------------------------
# Step 3: Enhanced Validation Function
# -----------------------------
def validate(model, val_loader, criterion, device):
    model.eval()
    val_loss = 0
    correct = 0
    total = 0
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    accuracy = 100. * correct / total
    
    # Calculate additional metrics
    from sklearn.metrics import precision_recall_fscore_support
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_predictions, average='binary')
    
    return val_loss / len(val_loader), accuracy, precision, recall, f1

# -----------------------------
# Step 4: Enhanced Training Function with Early Stopping
# -----------------------------
def train(model, train_loader, val_loader, criterion, optimizer, scheduler, device, epochs=50, patience=10):
    best_acc = 0
    patience_counter = 0
    train_losses = []
    val_losses = []
    val_accuracies = []
    
    for epoch in range(epochs):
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
            
            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        train_acc = 100. * correct / total
        train_loss = running_loss / len(train_loader)
        
        val_loss, val_acc, precision, recall, f1 = validate(model, val_loader, criterion, device)
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accuracies.append(val_acc)
        
        print(f"Epoch {epoch+1}/{epochs}")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        print(f"  Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")

        # Learning rate scheduling
        if scheduler:
            if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        # Early stopping
        if val_acc > best_acc:
            best_acc = val_acc
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
                'train_losses': train_losses,
                'val_losses': val_losses,
                'val_accuracies': val_accuracies
            }, f"best_{args.model}_pneumonia_enhanced.pth")
            print(f"✅ Best model saved with Val Acc: {best_acc:.2f}%")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"🛑 Early stopping triggered after {patience} epochs without improvement")
                break
    
    return train_losses, val_losses, val_accuracies

# -----------------------------
# Step 5: Class Balancing and Data Loading
# -----------------------------
def create_weighted_sampler(dataset):
    """Create weighted sampler to handle class imbalance"""
    labels = [dataset[i][1] for i in range(len(dataset))]
    class_weights = compute_class_weight('balanced', classes=np.unique(labels), y=labels)
    sample_weights = [class_weights[label] for label in labels]
    return WeightedRandomSampler(sample_weights, len(sample_weights))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="densenet", help="resnet or densenet")
    parser.add_argument("--epochs", type=int, default=50, help="number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="batch size")
    parser.add_argument("--lr", type=float, default=0.0001, help="learning rate")
    parser.add_argument("--patience", type=int, default=10, help="early stopping patience")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # -----------------------------
    # Step 6: Load Dataset with Enhanced Transforms
    # -----------------------------
    train_transform, val_transform = get_transforms()
    
    # Load training data
    train_dataset = datasets.ImageFolder(root="data/raw", transform=train_transform)
    val_dataset = datasets.ImageFolder(root="data/raw", transform=val_transform)
    
    # Split dataset
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_dataset, val_dataset = random_split(train_dataset, [train_size, val_size])
    
    # Create weighted sampler for training
    train_sampler = create_weighted_sampler(train_dataset)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=train_sampler)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    # -----------------------------
    # Step 7: Initialize Enhanced Model
    # -----------------------------
    model = get_model(args.model, num_classes=2, dropout_rate=0.5).to(device)

    # -----------------------------
    # Step 8: Enhanced Training Setup
    # -----------------------------
    # Use weighted loss for class imbalance
    class_weights = torch.tensor([1.0, 2.0]).to(device)  # Give more weight to pneumonia class
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    # Use AdamW optimizer with weight decay
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    
    # Enhanced learning rate scheduling
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )

    # -----------------------------
    # Step 9: Train Enhanced Model
    # -----------------------------
    print(f"Starting training with {args.model}...")
    train_losses, val_losses, val_accuracies = train(
        model, train_loader, val_loader, criterion, optimizer, scheduler, 
        device, args.epochs, args.patience
    )
    
    print(f"Training completed! Best validation accuracy: {max(val_accuracies):.2f}%")
