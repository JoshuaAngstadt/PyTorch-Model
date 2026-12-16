# PyTorch FashionMNIST Classifier

A simple neural network built using PyTorch to classify images of clothing
from the FashionMNIST dataset.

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

## Model Architecture

The specific parameters of the neural network change often, as I use this project to sandbox different combinations of depth and nodal width to determine optimal settings.

The structure of the code is designed as follows:
- train_test.py  #Entry point to construct, train, and test the model
- data.py        #Initialize and populate data loaders.
- nn_model.py    #Initialize NeuralNetwork class
- evaluate.py    #Test and analyze the model

## Installation

Install the required Python libraries:

pip install torch torchvision matplotlib

## Usage

Run the script:

train_test.py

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

Below is a sample output of train_test.py:

Epoch: 1 Accuracy: 39.1%, Avg loss: 2.203337

Epoch: 2 Accuracy: 38.3%, Avg loss: 2.024420

Epoch: 3 Accuracy: 45.0%, Avg loss: 1.711423

Epoch: 4 Accuracy: 58.7%, Avg loss: 1.416028

Epoch: 5 Accuracy: 63.0%, Avg loss: 1.217298

Epoch: 6 Accuracy: 65.0%, Avg loss: 1.084687

Epoch: 7 Accuracy: 66.1%, Avg loss: 0.991472

Epoch: 8 Accuracy: 67.1%, Avg loss: 0.922985

Epoch: 9 Accuracy: 67.9%, Avg loss: 0.873202

Epoch: 10 Accuracy: 69.1%, Avg loss: 0.834419

Epoch: 11 Accuracy: 70.2%, Avg loss: 0.804309

Epoch: 12 Accuracy: 71.5%, Avg loss: 0.779320

Epoch: 13 Accuracy: 72.3%, Avg loss: 0.757604

Epoch: 14 Accuracy: 72.1%, Avg loss: 0.741416

Epoch: 15 Accuracy: 73.6%, Avg loss: 0.724742

Epoch: 16 Accuracy: 74.5%, Avg loss: 0.706439

Epoch: 17 Accuracy: 75.4%, Avg loss: 0.693019

Epoch: 18 Accuracy: 75.8%, Avg loss: 0.678673

Epoch: 19 Accuracy: 76.8%, Avg loss: 0.666278

Epoch: 20 Accuracy: 77.1%, Avg loss: 0.655857

<img width="843" height="680" alt="image" src="https://github.com/user-attachments/assets/e432a33e-ecad-4694-a113-8c04bba6c1e0" />


## References

- PyTorch Quickstart Tutorial - https://pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html
- FashionMNIST Dataset - https://github.com/zalandoresearch/fashion-mnist
