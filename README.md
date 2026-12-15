# PyTorch FashionMNIST Classifier

A simple neural network built using PyTorch to classify images of clothing
from the FashionMNIST dataset.

I created this project as a tutorial to explore neural network architecture, training, and testing using PyTorch.

## Overview

The network is trained to classify images from the FashionMNIST dataset. The possible categories are:
- T-shirt/top
- Trouser
- Pullover
- Dress
- Coat
- Sandal
- Shirt
- Sneaker
- Bag
- Ankle boot

The dataset contains 60,000 training images and 10,000 testing images.

Both training and testing of the model are executed in this script.

## Model Architecture

The structure of the neural network changes often, as I use this project to sandbox different combinations of depth and nodal width to determine optimal settings.

## Installation

Install the required Python libraries:

pip install torch torchvision matplotlib

## Usage

Run the script:

PyTorch_MNIST_Train_Test_Combo.py

The FashionMNIST dataset will automatically download when the script is initially run.

During each epoch, the script:

1. Trains the network on the training dataset.
2. Evaluates the network against the testing dataset.
3. Prints the classification accuracy and average test loss.
4. Records the accuracy for visualization.

After training completes, a graph displays testing accuracy over time.

## Results

The accuracy graph illustrates how the network's classification
performance changes with additional training.

## References

- PyTorch Quickstart Tutorial - https://pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html
- FashionMNIST Dataset - https://github.com/zalandoresearch/fashion-mnist
