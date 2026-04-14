# train2.py
# 电子科技大学 - 基于多模态视觉的无人机森林火灾早期识别技术
# 使用方法: python train2.py --epochs 10 --batch-size 16
# 修改：从全局训练改为随机选取200张图片训练

import argparse
import time
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split, Subset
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


def get_data_loaders(data_dir, batch_size=32, img_size=254, val_split=0.1, num_samples=200, seed=42):
    """
    修改：随机选取指定数量的图片进行训练
    """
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
    
    # 获取类别信息
    class_names = full_train_dataset.classes
    class_to_idx = full_train_dataset.class_to_idx
    
    print(f"原始训练集大小: {len(full_train_dataset)} 张")
    
    # 如果指定了样本数量，则随机选取指定数量的图片
    if num_samples and num_samples < len(full_train_dataset):
        # 设置随机种子以确保可重复性
        random.seed(seed)
        torch.manual_seed(seed)
        
        # 获取所有样本的索引
        all_indices = list(range(len(full_train_dataset)))
        
        # 确保每个类别都有一定数量的样本
        num_classes = len(class_names)
        samples_per_class = num_samples // num_classes
        
        selected_indices = []
        
        # 为每个类别选取大致相等数量的样本
        for class_idx, class_name in enumerate(class_names):
            # 获取当前类别的所有样本索引
            class_indices = [i for i, (_, label) in enumerate(full_train_dataset.samples) 
                            if label == class_idx]
            
            # 从当前类别中随机选取样本
            if len(class_indices) > 0:
                # 如果当前类别的样本数少于需要的数量，则全部选取
                num_to_select = min(samples_per_class, len(class_indices))
                selected_class_indices = random.sample(class_indices, num_to_select)
                selected_indices.extend(selected_class_indices)
        
        # 如果选取的样本数少于目标数，从剩余的样本中随机选取补足
        if len(selected_indices) < num_samples:
            remaining_indices = [i for i in all_indices if i not in selected_indices]
            additional_needed = num_samples - len(selected_indices)
            if additional_needed <= len(remaining_indices):
                additional_indices = random.sample(remaining_indices, additional_needed)
                selected_indices.extend(additional_indices)
            else:
                selected_indices.extend(remaining_indices)
                print(f"警告: 只能选取 {len(selected_indices)} 张图片，少于目标的 {num_samples} 张")
        
        # 打乱选取的索引顺序
        random.shuffle(selected_indices)
        selected_indices = selected_indices[:num_samples]  # 确保不超过目标数量
        
        # 创建子集
        train_dataset = Subset(full_train_dataset, selected_indices)
        
        # 统计各类别的样本数
        class_counts = {class_name: 0 for class_name in class_names}
        for idx in selected_indices:
            _, label = full_train_dataset.samples[idx]
            class_counts[class_names[label]] += 1
        
        print(f"随机选取 {len(selected_indices)} 张图片用于训练:")
        for class_name, count in class_counts.items():
            print(f"  {class_name}: {count} 张")
        
        # 分割训练集和验证集
        val_size = int(len(train_dataset) * val_split)
        train_size = len(train_dataset) - val_size
        train_dataset, val_dataset = random_split(
            train_dataset, [train_size, val_size],
            generator=torch.Generator().manual_seed(seed)
        )
        
        # 验证集使用不同的transform
        val_dataset.dataset = full_train_dataset
        val_dataset.dataset.transform = val_transform
        
    else:
        # 如果没有指定num_samples或指定数量大于等于数据集大小，则使用全部数据
        print(f"使用全部 {len(full_train_dataset)} 张图片进行训练")
        
        val_size = int(len(full_train_dataset) * val_split)
        train_size = len(full_train_dataset) - val_size
        train_dataset, val_dataset = random_split(
            full_train_dataset, [train_size, val_size],
            generator=torch.Generator().manual_seed(seed)
        )
        val_dataset.dataset.transform = val_transform
    
    # 测试集（保持不变）
    test_dir = data_dir / "Test"
    test_dataset = datasets.ImageFolder(test_dir, transform=val_transform)
    
    # 创建DataLoader
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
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
    parser.add_argument('--num-samples', type=int, default=200, 
                       help='随机选取的图片数量进行训练，设置为0或负数则使用全部数据')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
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
    
    # 打印训练设置
    if args.num_samples and args.num_samples > 0:
        print(f"\n训练设置: 随机选取 {args.num_samples} 张图片进行训练")
    else:
        print(f"\n训练设置: 使用全部数据训练")
    
    train_loader, val_loader, test_loader, class_names = get_data_loaders(
        data_dir, args.batch_size, args.img_size, args.val_split, 
        args.num_samples, args.seed
    )
    
    # 如果批次大小大于训练集大小，调整批次大小
    if len(train_loader.dataset) < args.batch_size:
        print(f"警告: 训练集大小({len(train_loader.dataset)})小于批次大小({args.batch_size})")
        print(f"将批次大小调整为训练集大小")
        train_loader = DataLoader(train_loader.dataset, batch_size=len(train_loader.dataset), 
                                 shuffle=True, num_workers=0)
    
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