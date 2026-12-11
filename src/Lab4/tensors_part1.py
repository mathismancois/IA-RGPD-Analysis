'''
Lab 4 / Part 1 :

Authors Mathis MANCOIS and Maxim SCHWARTZ
'''


import torch
import numpy as np
import matplotlib.pyplot as plt

import ipdb 

torch.manual_seed(0)
cloud_1 = torch.randn(100, 2) * 0.5
cloud_2 = torch.randn(100, 2) * 0.5 + torch.tensor([3.0, 2.0])
X = torch.cat([cloud_1, cloud_2], dim=0)
print(X.shape)      # torch.Size([200, 2])

plt.figure(figsize=(6,6))
plt.scatter(x=X[:, 0].numpy(), y=X[:, 1].numpy(), alpha=0.5)
plt.title("Cloud points (tensor)")
plt.grid(True)
# plt.show()

mean_feature = X.mean(dim=0)
mean_samples = X.mean(dim=1)

print(f"Mean feature: {mean_feature.shape} and mean samples: {mean_samples.shape}")

mean_std = X.std(dim=0, unbiased=False)
X_var = (X-mean_feature) / mean_std
print("X standardisé - Moyenne :", X_var.mean(dim=0), "| Écart-type :", X_var.std(dim=0, unbiased=False))


w = torch.tensor([0.6], requires_grad=True)

J = 0.5 * w**2 - 3 * w + 5     # forward pass: operations are recorded
J.backward()                   # backward pass: compute dJ/dw
print("dJ/dw =", w.grad.item())   # check by hand: the derivative is w - 3
J = 0.5 * w**2 - 3 * w + 5     # forward pass: operations are recorded
J.backward()                   # backward pass: compute dJ/dw
print("dJ/dw =", w.grad.item())   # check by hand: the derivative is w - 3

print("On observe un accummulation des gradients car nous n'appelons pas optimizer.zero_grad()")