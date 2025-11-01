import os
import torch
import torch.nn as nn
import torchvision as tv
from torchvision.models import vgg16, VGG16_Weights
from torch.utils.tensorboard import SummaryWriter

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 1. 数据：CIFAR-10 32→224
    transform = tv.transforms.Compose([
        tv.transforms.Resize(224),
        tv.transforms.ToTensor(),
        tv.transforms.Normalize([0.485, 0.456, 0.406],
                                [0.229, 0.224, 0.225])
    ])
    train_set = tv.datasets.CIFAR10(root='./data', train=True,
                                    download=True, transform=transform)
    test_set = tv.datasets.CIFAR10(root='./data', train=False,
                                   download=True, transform=transform)
    # Win11 安全：num_workers=0
    train_ld = torch.utils.data.DataLoader(train_set, batch_size=32,
                                           shuffle=True, num_workers=0)
    test_ld = torch.utils.data.DataLoader(test_set, batch_size=32,
                                          shuffle=False, num_workers=0)

    # 2. 模型：weights= 加载，冻结特征
    model = vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
    for p in model.features.parameters():
        p.requires_grad = False
    model.classifier[6] = nn.Linear(4096, 10)  # 只换头
    model = model.to(device)

    # 3. 优化器：只训最后一层
    optimizer = torch.optim.Adam(model.classifier[6].parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    # 4. TensorBoard
    os.makedirs('vgg16_quick/logs', exist_ok=True)
    writer = SummaryWriter('vgg16_quick/logs')

    # 5. 训练 5 epoch
    best_acc = 0.0
    for epoch in range(1, 6):
        # ---- 训练 ----
        model.train()
        running_loss, running_correct = 0.0, 0
        for x, y in train_ld:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * x.size(0)
            running_correct += (out.argmax(1) == y).sum().item()
        train_acc = running_correct / len(train_ld.dataset)

        # ---- 验证 ----
        model.eval()
        with torch.no_grad():
            correct = total = 0
            for x, y in test_ld:
                x, y = x.to(device), y.to(device)
                correct += (model(x).argmax(1) == y).sum().item()
                total += y.size(0)
            val_acc = correct / total

        # 写日志 &打印
        writer.add_scalar('acc/train', train_acc, epoch)
        writer.add_scalar('acc/val', val_acc, epoch)
        writer.add_scalar('loss/train', running_loss / len(train_ld.dataset), epoch)
        print(f'Epoch{epoch}  train_acc={train_acc:.4f}  val_acc={val_acc:.4f}')
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), 'vgg16_quick/best.pth')

    writer.close()
    print(f'best_acc={best_acc:.4f}')

if __name__ == '__main__':
    main()

    # 自动生成 acc_curve.png
    import matplotlib.pyplot as plt
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    ea = EventAccumulator('vgg16_quick/logs').Reload()
    train = [(s.step, s.value) for s in ea.Scalars('acc/train')]
    val = [(s.step, s.value) for s in ea.Scalars('acc/val')]
    plt.plot(*zip(*train), label='train')
    plt.plot(*zip(*val), label='val', marker='o')
    plt.title('VGG16 Fine-tune (5 epoch)');
    plt.xlabel('epoch');
    plt.ylabel('accuracy')
    plt.legend();
    plt.tight_layout()
    plt.savefig('vgg16_quick/logs/acc_curve.png', dpi=200)
    print('✅ 已保存 acc_curve.png')