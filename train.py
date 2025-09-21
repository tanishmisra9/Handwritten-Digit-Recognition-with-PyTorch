import torch
import torch.optim as optim
import torch.nn as nn
from torchvision import datasets
from torchvision.transforms import ToTensor
from torch.utils.data import DataLoader

# Import custom modules
from model import CNN
from engine import train, test

# setting up and Importing the Dataset

train_data = datasets.MNIST(
    root = 'data',
    train = True, # Loads train set
    transform = ToTensor(), # Transform to multi-dimensional matrix, Tensor
    download = True
)

test_data = datasets.MNIST(
    root = 'data',
    train = False, # Loads test set
    transform = ToTensor(),
    download = True
)

train_data.data.shape  # torch.Size([60000, 28, 28])
test_data.data.shape   # torch.Size([10000, 28, 28])
train_data.targets.shape  # torch.Size([60000])

# creating Data Loader

from torch.utils.data import DataLoader

loaders = {
    'train': DataLoader(
        train_data,
        batch_size=100,
        shuffle=True,
        num_workers=1
    ),

    'test': DataLoader(
        test_data,
        batch_size=100,
        shuffle=True,
        num_workers=1
    )
}

device = torch.device('cpu') # my local machine does not have CUDA
model = CNN().to(device)
optimizer = optim.Adam(model.parameters(), lr = 0.001) 
loss_function = nn.CrossEntropyLoss()

# Starting the Dataset Training Process

# Creates a block of code that only runs
# when the script is executed directly

if __name__ == '__main__':
    for epoch in range(1, 11):
        train(epoch, model, loaders, optimizer, loss_function, device)
        test(model, loaders, loss_function, device)
    
    # saves model

    torch.save(model.state_dict(), 'mnist_cnn_model.pth')
    print("Trained model saved to mnist_cnn_model.pth")