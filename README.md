# MNIST Digit Classifier

![License: MIT](https://img.shields.io/badge/license-MIT-blue) ![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)

A Convolutional Neural Network (CNN) built with PyTorch to classify handwritten digits from the MNIST dataset. This project features a modular codebase organized for readability and reusability, achieving 98% accuracy on the test set.

---

## Project Structure

This project is organized into a modular structure, making the code easier to maintain and understand.

- **`model.py`**: Defines the `CNN` class, which contains the model architecture.
- **`engine.py`**: Contains the core `train()` and `test()` functions that handle the model's training and evaluation logic.
- **`train.py`**: The main executable script that loads the data, initializes the model, and runs the complete training and saving process.
- **`visualize.py`**: A script to load the trained model and visualize its prediction on a random image from the test set.

---

## Setup and Usage

These are the steps to run the project locally.

### 1. Train the Model

The MNIST dataset will be automatically downloaded. To start the training process, run the `train.py` script. This will train the model for 10 epochs and save the trained weights to a file named `mnist_cnn_model.pth`.

```bash
python train.py
```

### 2. Visualize a Prediction

After the model is trained, you can run the visualization script to see it predict a random digit from the test set.

```bash
python visualize.py
```

---
