import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import random_split, DataLoader
import matplotlib.pyplot as plt
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

import ipdb

# Part 2.a

# ToTensor(): images in [0, 1]; Normalize: maps them to [-1, 1]
transform = transforms.Compose([transforms.ToTensor(),
                                transforms.Normalize((0.5,)*3, (0.5,)*3)])

full_trainset = torchvision.datasets.CIFAR10(root="./data", train=True,  download=True, transform=transform)
testset       = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)
classes = ("plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")

# A validation set, carved out of the training data, to monitor overfitting
g = torch.Generator().manual_seed(0)
trainset, valset = random_split(full_trainset, [45000, 5000], generator=g)

batch_size = 64
trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True)
valloader   = DataLoader(valset,   batch_size=batch_size, shuffle=False)
testloader  = DataLoader(testset,  batch_size=batch_size, shuffle=False)

print(f"Number of baches: {len(trainloader)}")

def imshow(img):
    img = img / 2 + 0.5                      # un-normalize, back to [0, 1]
    plt.imshow(np.transpose(img.numpy(), (1, 2, 0)))
    plt.axis("off")
    # plt.show()

images, labels = next(iter(trainloader))     # first batch
print("batch shape:", images.shape)          # (batch_size, 3, 32, 32)
imshow(torchvision.utils.make_grid(images[:8]))
print(" ".join(classes[labels[j]] for j in range(8)))



# Part 2.b

device = torch.device("cpu")
print("Running on:", device)

class CIFAR_CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=6, kernel_size=3)
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=3)
        self.fc1 = nn.Linear(16 * 6 * 6, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)  # 10 classes en sortie

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)  # Pas d'activation sur la couche finale (géré par CrossEntropyLoss)

net = CIFAR_CNN().to(device)
print("Nombre total de paramètres :", sum(p.numel() for p in net.parameters()))

# Vérification de la shape en sortie avec un batch fictif de 8 images
test_batch = torch.randn(8, 3, 32, 32).to(device)
print("Shape de sortie :", net(test_batch).shape)  # Doit retourner torch.Size([8, 10])

x = torch.randn(1, 3, 32, 32)
x = F.max_pool2d(F.relu(net.conv1(x)), 2); print("after block 1:", x.shape)
x = F.max_pool2d(F.relu(net.conv2(x)), 2); print("after block 2:", x.shape)
x = torch.flatten(x, 1);                   print("after flatten:", x.shape)



# Part 2.c

criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(net.parameters(), lr=0.01, momentum=0.9)



# Part 2.d

def train_one_epoch(net, loader, criterion, optimizer, device):
    net.train()                                  # training mode
    running_loss = 0.0
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)

        ###  1. reset the gradients
        optimizer.zero_grad()
        ###  2. forward pass
        output = net(inputs)
        ###  3. loss
        loss = criterion(output, labels)
        ###  4. backward pass
        loss.backward()
        ###  5. update the weights
        optimizer.step()

        running_loss += loss.item()              # .item(): a plain number, not a tensor
    return running_loss / len(loader)

ipdb.set_trace()