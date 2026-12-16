import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2

#print("Download training data from open datasets.")
training_data = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]),
)

#print("Download test data from open datasets.")
test_data = datasets.FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]),
)

#print("Create data loaders")
def get_train_dataloader(bsize):
    return DataLoader(training_data, batch_size=bsize, shuffle=True)

def get_test_dataloader(bsize):
    return DataLoader(test_data, batch_size=bsize)