# train2.py
# 电子科技大学 - 基于多模态视觉的无人机森林火灾早期识别技术
# 使用方法: python train2.py --epochs 10 --batch-size 16

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import transforms, datasets
from torch.optim.lr_scheduler import CosineAnnealingLR


class CNNBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )
    
    def forward(self, x):
        return self.conv(x)


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        attn_out, _ = self.attention(x, x, x)
        x = self.norm1(x + attn_out)
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        return x


class CNNTransformerClassifier(nn.Module):
    def __init__(self, num_classes=2, img_size=254):
        super().__init__()
        self.cnn = nn.Sequential(
            CNNBlock(3, 32),
            CNNBlock(32, 64),
            CNNBlock(64, 128),
            CNNBlock(128, 256),
            CNNBlock(256, 512),
        )
        self.feature_dim = 512
        self.transformer = TransformerBlock(dim=self.feature_dim, num_heads=8)
        self.classifier = nn.Sequential(
            nn.Linear(self.feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        x = self.cnn(x)
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.transformer(x)
        x = x.mean(dim=1)
        out = self.classifier(x)
        return out


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


PROJECT_ROOT = Path(__file__).parent


def get_device():
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"使用GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("使用CPU")
    return device


def get_data_loaders(data_dir, batch_size=32, img_size=254, val_split=0.1):
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    train_dir = data_dir / "Training"
    full_train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    
    val_size = int(len(full_train_dataset) * val_split)
    train_size = len(full_train_dataset) - val_size
    train_dataset, val_dataset = random_split(
        full_train_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    val_dataset.dataset.transform = val_transform
    
    test_dir = data_dir / "Test"
    test_dataset = datasets.ImageFolder(test_dir, transform=val_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    class_names = full_train_dataset.classes
    print(f"类别: {class_names}")
    print(f"训练集: {len(train_dataset)} 张")
    print(f"验证集: {len(val_dataset)} 张")
    print(f"测试集: {len(test_dataset)} 张")
    
    return train_loader, val_loader, test_loader, class_names


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    
    return total_loss / len(loader), 100.0 * correct / total


def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    return total_loss / len(loader), 100.0 * correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--img-size', type=int, default=254)
    parser.add_argument('--val-split', type=float, default=0.1)
    parser.add_argument('--experiment-name', type=str, default='cnn_transformer_exp1')
    args = parser.parse_args()
    
    print("=" * 60)
    print("CNN + Transformer 森林火灾识别训练")
    print(f"项目根目录: {PROJECT_ROOT}")
    print("=" * 60)
    
    device = get_device()
    
    data_dir = PROJECT_ROOT / "data"
    if not data_dir.exists():
        print(f"错误: 数据目录不存在 - {data_dir}")
        return
    
    train_loader, val_loader, test_loader, class_names = get_data_loaders(
        data_dir, args.batch_size, args.img_size, args.val_split
    )
    
    model = CNNTransformerClassifier(num_classes=len(class_names), img_size=args.img_size)
    model = model.to(device)
    
    num_params = count_parameters(model)
    print(f"\n模型参数量: {num_params:,}")
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    best_val_acc = 0
    best_epoch = 0
    
    print("\n开始训练...")
    print("-" * 60)
    
    for epoch in range(1, args.epochs + 1):
        start_time = time.time()
        
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step()
        
        epoch_time = time.time() - start_time
        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
              f"Time: {epoch_time:.1f}s")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            model_path = PROJECT_ROOT / "models" / f"{args.experiment_name}_best.pt"
            model_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), model_path)
            print(f"  -> 保存最佳模型 (Val Acc: {val_acc:.2f}%)")
    
    print("\n" + "=" * 60)
    print("在测试集上评估...")
    
    model_path = PROJECT_ROOT / "models" / f"{args.experiment_name}_best.pt"
    model.load_state_dict(torch.load(model_path, map_location=device))
    test_loss, test_acc = validate(model, test_loader, criterion, device)
    
    print(f"测试集准确率: {test_acc:.2f}%")
    print(f"最佳验证准确率: {best_val_acc:.2f}% (Epoch {best_epoch})")
    print("=" * 60)
    
    print("\n与YOLO基线对比 (85%)")
    print(f"本模型测试准确率: {test_acc:.2f}%")


if __name__ == "__main__":
    main()