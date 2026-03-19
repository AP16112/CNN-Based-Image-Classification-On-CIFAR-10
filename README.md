# CNN-Based Image Classification on CIFAR-10 (PyTorch)
## Overview
This project implements a Convolutional Neural Network (CNN) using PyTorch to classify images from the CIFAR-10 dataset.
Unlike traditional machine learning methods, CNNs automatically learn spatial hierarchies of features — detecting simple edges in early layers and complex structures (like wings or wheels) in deeper layers.
The model achieves a balance between feature extraction and computational efficiency, demonstrating the practical application of deep learning in computer vision.

## Objectives
- Pipeline Construction: Build an end-to-end vision pipeline using torchvision.transforms and DataLoader.
- Feature Extraction: Utilize convolutional layers with 32, 64, and 128 filters to capture image patterns.
- Normalization: Scale pixel values to the range [-1, 1] for faster convergence.
- Evaluation: Monitor training vs. validation loss to identify and mitigate overfitting.

## Tools & Technologies
- Python → Core programming language
- PyTorch → Deep learning framework for building and training the CNN
- Torchvision → Utilities and CIFAR-10 dataset
- Matplotlib & Pandas → Visualization of training/validation loss curves
- Jupyter Notebook → Development environment

## Dataset: CIFAR-10
- Total Images: 60,000
- Split: 50,000 Training  10,000 Testing
- Dimensions: 32 × 32 pixels (RGB)
- Classes: Airplane, Automobile, Bird, Cat, Deer, Dog, Frog, Horse, Ship, Truck

## Methodology
1. Data Preprocessing
- ToTensor() → scales pixel values from [0,255] → [0,1]
- Normalize(mean=0.5, std=0.5) → maps values to [-1,1] for all 3 channels
- Batching: DataLoader with batch size = 64, shuffling enabled for training set
2. Model Architecture
The CNN consists of a sequential feature extractor followed by a fully connected classifier:
- Conv Layer 1: 3 input channels → 32 filters, ReLU, 2×2 MaxPool
- Conv Layer 2: 32 → 64 filters, ReLU, 2×2 MaxPool
- Conv Layer 3: 64 → 128 filters, ReLU, 2×2 MaxPool
- Flattening: Converts 4×4×128 feature maps → 2048 vector
- Fully Connected Layer: 2048 → 256, ReLU
- Output Layer: 256 → 10 (Softmax for multi-class classification)
3. Training Logic
- Loss Function: nn.CrossEntropyLoss()
- Optimizer: Adam
- Epochs: 10
- Evaluation Metric: Accuracy

## Model Evaluation
The model was evaluated on 10,000 unseen test images.

| Metric              | Value   |
|---------------------|---------|
| Total Test Samples  | 10,000  |
| Correct Predictions | 7,630   |
| Final Accuracy      | 76.3%   |

## Key Insight
Validation loss began to rise after epoch 6 while training loss continued to drop (~0.14). This indicates overfitting. Early stopping at epoch 5 is recommended for optimal generalization.

## Key Insights
- CNNs effectively capture spatial hierarchies in images
- Pooling layers reduce overfitting and computation
- Normalization significantly improves convergence
- Monitoring validation loss is critical to avoid overfitting

## Conclusion
This project demonstrates the power of PyTorch-based CNNs in solving image classification problems. The model successfully learns visual patterns and achieves strong performance on the CIFAR-10 dataset.

## Future Scope
- Regularization: Add Dropout layers or Batch Normalization
- Data Augmentation: Apply random crops and horizontal flips for robustness
- Transfer Learning: Experiment with pre-trained models like ResNet18 from torchvision.models
- Hyperparameter Tuning: Optimize learning rate, batch size, and architecture depth
- Deployment: Wrap the model in Flask or FastAPI for real-time predictions
- Mobile Applications: Convert model to TorchScript for mobile deployment
