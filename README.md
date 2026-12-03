# DL- Convolutional Autoencoder for Image Denoising

## AIM
To develop a convolutional autoencoder for image denoising application.

## Problem Statement and Dataset

To develop a Denoising Autoencoder using PyTorch to remove noise from images and reconstruct clear images similar to the original input images.

DATASET;
MNIST handwritten digit dataset containing grayscale images of handwritten digits (0–9), with image dimensions of 28 × 28 pixels. The dataset is divided into training and testing sets.

## DESIGN STEPS
### STEP 1: 

Import the required libraries, including PyTorch, Torchvision, NumPy, and Matplotlib.

### STEP 2: 

Load the MNIST dataset and convert images into tensors using Torchvision transforms.

### STEP 3: 

Add random Gaussian noise to the original images using a noise factor of 0.5.

### STEP 4: 

Build a Convolutional Autoencoder with encoder and decoder layers.

### STEP 5: 

Train the model using Adam optimizer and Mean Squared Error (MSE) loss for 5 epochs.

### STEP 6: 

1. Evaluate the model by comparing original, noisy, and denoised images visually.

## PROGRAM

### Name: JANAGIRAMAN M

### Register Number: 212224230101

```python
# Autoencoder for Image Denoising using PyTorch
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
from torchsummary import summary
```
```python
# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```
```python
# Transform: Normalize and convert to tensor
transform = transforms.Compose([
    transforms.ToTensor()
])
```
```python
# Load MNIST dataset
dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(dataset, batch_size=128, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

```
```python
# Add noise to images
def add_noise(inputs, noise_factor=0.5):
    noisy = inputs + noise_factor * torch.randn_like(inputs)
    return torch.clamp(noisy, 0., 1.)

```
```python
# Define Autoencoder
class DenoisingAutoencoder(nn.Module):
    def __init__(self):
        super(DenoisingAutoencoder, self).__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),  # [1,28,28] -> [32,14,14]
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), # [32,14,14] -> [64,7,7]
            nn.ReLU(),
        )

        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),  # [64,7,7] -> [32,14,14]
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, kernel_size=3, stride=2, padding=1, output_padding=1),   # [32,14,14] -> [1,28,28]
            nn.Sigmoid()  # Output between 0 and 1
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x
```
```python
# Initialize model, loss function and optimizer
model = DenoisingAutoencoder().to(device)
criterion = nn.MSELoss()               # Mean Squared Error for reconstruction
optimizer = optim.Adam(model.parameters(), lr=0.001)
```
```python
# Print model summary
summary(model, input_size=(1, 28, 28))
```
```python
# Train the autoencoder
def train(model, loader, criterion, optimizer, epochs=5):
    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for images, _ in loader:
            images = images.to(device)
            noisy_images = add_noise(images).to(device)

            optimizer.zero_grad()
            outputs = model(noisy_images)
            loss = criterion(outputs, images)   # Compare denoised output vs original clean image
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(loader)
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}")
```
```python
# Evaluate and visualize
def visualize_denoising(model, loader, num_images=10):
    model.eval()
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device)
            noisy_images = add_noise(images).to(device)
            outputs = model(noisy_images)
            break

    images = images.cpu().numpy()
    noisy_images = noisy_images.cpu().numpy()
    outputs = outputs.cpu().numpy()

    print("Name: JANAGIRAMAN M")
    print("Register Number: 212224230101")
    plt.figure(figsize=(18, 6))
    for i in range(num_images):
        # Original
        ax = plt.subplot(3, num_images, i + 1)
        plt.imshow(images[i].squeeze(), cmap='gray')
        ax.set_title("Original")
        plt.axis("off")

        # Noisy
        ax = plt.subplot(3, num_images, i + 1 + num_images)
        plt.imshow(noisy_images[i].squeeze(), cmap='gray')
        ax.set_title("Noisy")
        plt.axis("off")

        # Denoised
        ax = plt.subplot(3, num_images, i + 1 + 2 * num_images)
        plt.imshow(outputs[i].squeeze(), cmap='gray')
        ax.set_title("Denoised")
        plt.axis("off")

    plt.tight_layout()
    plt.show()
```
```python
# Run training and visualization
train(model, train_loader, criterion, optimizer, epochs=5)
visualize_denoising(model, test_loader)
```



### OUTPUT

### Model Summary

<img width="532" height="423" alt="image" src="https://github.com/user-attachments/assets/4bf1af81-0542-475a-9074-6acb79266536" />


## Original vs Noisy Vs Reconstructed Image
<img width="816" height="442" alt="image" src="https://github.com/user-attachments/assets/29596b07-af23-4bb2-9e4a-6d7498983a72" />

## RESULT


The Denoising Autoencoder was successfully trained to remove noise from MNIST handwritten digit images and reconstruct cleaner images, demonstrating effective image denoising.
