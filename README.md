
# Digit Recognition

A handwritten digit recognition system built in Python using a custom neural network engine implemented from scratch with NumPy.

## Overview

This project explores the mathematical foundations of neural networks by implementing a feedforward neural network capable of classifying handwritten digits from 0 to 9.

Rather than relying on machine learning frameworks such as TensorFlow or PyTorch, the network implements its own forward propagation, backpropagation, gradient descent, and activation functions.

## Features

- Custom neural network engine
- Configurable network architecture
- Forward propagation and backpropagation
- Sigmoid activation functions
- Binary cross-entropy cost function
- Full-batch gradient descent
- Softmax-based prediction
- Pixel normalization and one-hot encoding
- Handwritten digit image reconstruction

## Network Architecture

```mermaid
flowchart LR
    A["28 × 28 Image"] --> B["784 Input Values"]
    B --> C["Hidden Layer: 10 Neurons"]
    C --> D["Output Layer: 10 Neurons"]
    D --> E["Softmax"]
    E --> F["Predicted Digit: 0–9"]
```

| Layer | Neurons | Activation |
| --- | ---: | --- |
| Input | 784 | None |
| Hidden | 10 | Sigmoid |
| Output | 10 | Sigmoid |

The network contains 7,960 trainable parameters, including weights and biases.

## Training Configuration

| Parameter | Value |
| --- | --- |
| Training Samples | 5,000 |
| Epochs | 5,000 |
| Learning Rate | 0.1 |
| Image Dimensions | 28 × 28 |
| Weight Initialization | Random Uniform (-1, 1) |
| Bias Initialization | Zero |
| Pixel Normalization | 0–1 |
| Output Classes | 10 |

## Neural Network Engine

The neural network engine is implemented independently of the digit recognition application.

It supports configurable fully connected network architectures and implements the mathematical operations required for training and inference.

The engine is responsible for:

- Initializing weights and biases
- Computing layer activations
- Calculating the cost function
- Propagating errors backward through the network
- Computing weight and bias gradients
- Updating trainable parameters

All matrix operations are performed using NumPy.

## Execution Pipeline

```mermaid
flowchart TD
    A[Load Training Dataset] --> B[Normalize Pixel Values]
    B --> C[One-Hot Encode Labels]
    C --> D[Initialize Neural Network]
    D --> E[Forward Propagation]
    E --> F[Calculate Cost]
    F --> G[Backpropagation]
    G --> H[Update Weights and Biases]
    H --> I{Training Complete?}
    I -->|No| E
    I -->|Yes| J[Load Test Sample]
    J --> K[Generate Prediction]
    K --> L[Display Predicted Digit]
```

## Sample Input

The program reconstructs the selected test sample and saves it as an image.

![Handwritten Digit](NUMBER.jpg)

## Repository Structure

```
DigitRecognition/
├── lib/
│   └── mlengine.py
├── main.py
├── Train.csv
├── test.csv
├── NUMBER.jpg
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/ThatChillProgrammer/DigitRecognition.git
cd DigitRecognition
```

Install the dependencies:

```bash
pip install numpy pillow
```

Run the program:

```bash
python3 main.py
```

To classify a different image, change the test sample index in `main.py`.

```python
prediction = prediction[145]
```

The program prints the training cost throughout each epoch, generates an image of the selected digit, and outputs the predicted class.

## Current Limitations

- The model is retrained every time the program runs.
- Training is limited to the first 5,000 samples.
- Classification accuracy is not automatically measured.
- The network uses fully connected layers rather than convolutional layers.
- Predictions are currently limited to samples from the test dataset.

## Future Improvements

- Model serialization and parameter loading
- Automated accuracy evaluation
- Confusion matrix visualization
- Training loss visualization
- Mini-batch gradient descent
- Additional activation functions
- Support for external handwritten images
- Comparison of different network architectures

## Technologies

- Python
- NumPy
- Pillow

## Project Motivation

The purpose of this project was to understand how neural networks operate at a mathematical and computational level by implementing the learning process directly, rather than treating a machine learning framework as a black box.
