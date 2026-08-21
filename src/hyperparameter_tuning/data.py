import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

MNIST_MEAN, MNIST_STD = 0.1307, 0.3081


def get_dataloaders(cfg):
    tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
        ]
    )
    full_train = datasets.MNIST(cfg.data.root, train=True, download=True, transform=tf)
    test = datasets.MNIST(cfg.data.root, train=False, download=True, transform=tf)

    generator = torch.Generator().manual_seed(cfg.seed)

    train_data, val_data = random_split(
        full_train,
        [1 - cfg.data.val_fraction, cfg.data.val_fraction],
        generator=generator,
    )

    train_loader = DataLoader(
        train_data, cfg.data.batch_size, shuffle=True, num_workers=cfg.data.num_workers
    )
    val_loader = DataLoader(
        val_data, cfg.data.batch_size, shuffle=False, num_workers=cfg.data.num_workers
    )
    test_loader = DataLoader(
        test, cfg.data.batch_size, shuffle=False, num_workers=cfg.data.num_workers
    )

    return train_loader, val_loader, test_loader
