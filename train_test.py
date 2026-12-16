import torch
#import argparse
from data import get_train_dataloader, get_test_dataloader
from nn_model import NeuralNetwork
from evaluate import get_loss_fn, train, test

import matplotlib.pyplot as plt


batch_size = 64
epochs = 20

device = "cpu" #Can use an accelrator here, but I don't have one

train_dataloader = get_train_dataloader(batch_size)
test_dataloader = get_test_dataloader(batch_size)

model = NeuralNetwork().to(device)
loss_fn = get_loss_fn()
optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)

results = []

for t in range(1, epochs + 1):
    train(train_dataloader, model, loss_fn, optimizer, device)
    percentcorrect = test(test_dataloader, model, loss_fn, t, device)
    results.append([t, percentcorrect])

plt.plot(*zip(*results))
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("FashionMNIST Test Accuracy")
plt.grid(True)
plt.savefig("accuracy.png", dpi=150, bbox_inches="tight")
plt.show()

torch.save(model.state_dict(), "model.pth")

print("Done!")
