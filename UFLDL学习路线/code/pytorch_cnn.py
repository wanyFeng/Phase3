"""现代框架练习：训练 MNIST 或 CIFAR-10 小型 CNN。"""

from __future__ import annotations

import argparse
import random


def parse_args():
    parser = argparse.ArgumentParser(description="训练一个用于图像分类的小型 CNN")
    parser.add_argument("--dataset", choices=("mnist", "cifar10"), default="mnist")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="使用少量随机数据离线检查完整训练流程，不下载数据集",
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
        parser.error("epochs、batch-size 必须为正数，num-workers 不能为负数")
    return args


def build_model(nn, channels: int, size: int):
    """构建 Conv → ReLU → Pool → FC 分类器。"""
    return nn.Sequential(
        nn.Conv2d(channels, 32, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(64 * (size // 4) * (size // 4), 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )


def choose_device(torch, requested: str):
    if requested == "cuda" and not torch.cuda.is_available():
        raise SystemExit("指定了 --device cuda，但当前 PyTorch/CUDA 不可用")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def main():
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader
        from torchvision import datasets, transforms
    except ImportError as exc:
        raise SystemExit(
            "当前 Python 缺少 PyTorch。若已创建 pytorch 环境，请运行："
            "conda run -n pytorch python pytorch_cnn.py --smoke-test"
        ) from exc

    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.dataset == "mnist":
        dataset_cls, channels, size = datasets.MNIST, 1, 28
        train_transform = test_transform = transforms.ToTensor()
    else:
        dataset_cls, channels, size = datasets.CIFAR10, 3, 32
        normalization = transforms.Normalize((.4914, .4822, .4465), (.247, .243, .261))
        train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(), transforms.ToTensor(), normalization,
        ])
        test_transform = transforms.Compose([transforms.ToTensor(), normalization])

    if args.smoke_test:
        train_set = datasets.FakeData(256, (channels, size, size), 10, transform=transforms.ToTensor())
        test_set = datasets.FakeData(128, (channels, size, size), 10, transform=transforms.ToTensor())
    else:
        train_set = dataset_cls(args.data_dir, train=True, download=True, transform=train_transform)
        test_set = dataset_cls(args.data_dir, train=False, download=True, transform=test_transform)

    device = choose_device(torch, args.device)
    pin_memory = device.type == "cuda"
    loader_options = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=pin_memory)
    train_loader = DataLoader(train_set, shuffle=True, **loader_options)
    test_loader = DataLoader(test_set, **loader_options)

    model = build_model(nn, channels, size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    print(f"device={device} dataset={'fake-' + args.dataset if args.smoke_test else args.dataset}")

    for epoch in range(args.epochs):
        model.train()
        loss_sum = sample_count = 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=pin_memory)
            labels = labels.to(device, non_blocking=pin_memory)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(labels)
            sample_count += len(labels)

        model.eval()
        correct = total = 0
        with torch.inference_mode():
            for images, labels in test_loader:
                images = images.to(device, non_blocking=pin_memory)
                labels = labels.to(device, non_blocking=pin_memory)
                predictions = model(images).argmax(1)
                correct += int((predictions == labels).sum().item())
                total += len(labels)
        print(f"epoch={epoch + 1} loss={loss_sum / sample_count:.4f} accuracy={correct / total:.4f}")


if __name__ == "__main__":
    main()
