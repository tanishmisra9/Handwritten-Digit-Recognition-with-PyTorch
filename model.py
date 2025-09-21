# the ML model: Convolutional Neural Network (CNN)
# interprets images in chunks, inspired by human vision

import torch.nn as nn
import torch.nn.functional as F

class CNN(nn.Module):

    def __init__(self):
        super(CNN, self).__init__()
        
        # convolutional layers use filters, also called kernels
        # to scan images and detect features

        # MNIST images are grayscale, there's only 1 channel
        # 10 output filters --> conv2 10 input channels
        self.conv1 = nn.Conv2d(1, 10, kernel_size=5)
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)
        self.conv2_drop = nn.Dropout2d()

        # 20 maps * 4 pixels high * 4 pixels wide = 320
        self.fc1 = nn.Linear(320, 50) # takes 320 features & shrinks down to 50
        self.fc2 = nn.Linear(50, 10) # 10 digits, 0-9

    def forward(self, x):

        # RELU introduces non-linearity
        # if the number is negative, it becomes 0

        # Max pooling shrinks the 
        # feature maps, keeps brightest pixel
        x = F.relu(F.max_pool2d(self.conv1(x), 2))

        # self.conv2_drop() a dropout layer that randomly ignores 
        # some neurons during training to 
        # prevent the model from overfitting
        x = F.relu(F.max_pool2d(self.conv2_drop(self.conv2(x)), 2))

        # flattened into a single, long 1D vector
        # this is necessary to use the linear fully connected layer
        x = x.view(-1, 320)

        x = F.relu(self.fc1(x))
        x = F.dropout(x, training=self.training)
        x = self.fc2(x)

        # returns probabilities
        return F.softmax(x)