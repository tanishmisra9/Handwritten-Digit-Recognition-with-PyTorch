# visualizes the model's prediction on a single, random image from the test set

import matplotlib.pyplot as plt
import torch
import random

from train import test_data
from model import CNN

device = torch.device('cpu')

# create the model's skeleton and load the trained weights into it
model = CNN().to(device)
model.load_state_dict(torch.load('mnist_cnn_model.pth'))

# select a random image to test the model
random_index = random.randint(0, len(test_data) - 1)

model.eval() # enable evaluation mode
data, target = test_data[random_index]
data = data.unsqueeze(0).to(device) # add a batch dimension
output = model(data)

# argmax finds the index of the highest probability
# that is the digit (0-9) the model chose
prediction = output.argmax(dim=1, keepdim=True).item()
print(f"The image is a {target} \nThe model predicted {prediction}")

# prepare image for plotting by removing extra dimensions
image = data.squeeze(0).squeeze(0).numpy()

plt.imshow(image, cmap='gray')
plt.title(f"Prediction: {prediction}")
plt.show() # keeps the plot window open until manually closed