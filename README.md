# CNN Object Detection and Bounding Box Regression

## Overview
A deep learning project using Convolutional Neural Networks (CNNs) to classify and localize geometric objects using PyTorch.

## Features
- CNN-based feature extraction
- Rectangle and ellipse classification
- Bounding box coordinate prediction
- Synthetic image dataset generation
- Intersection over Union (IoU) evaluation
- Training and validation loss visualization

## Technologies Used
- Python
- PyTorch
- NumPy
- Pillow
- Matplotlib

## Dataset
- Training images: 1600
- Validation images: 200
- Testing images: 200
- Image resolution: 64 × 64

## Installation

```bash
pip install -r requirements.txt
```

## Execution

```bash
python detector.py
```

## Model Performance

| Metric | Result |
|---|---|
| Classification Accuracy | 100% |
| Mean IoU | 0.7784 |
| Detection Success | 99.5% |
| Training Epochs | 15 |
| Final Training Loss | 0.0068 |
| Final Validation Loss | 0.0085 |

Results are based on a synthetic geometric-object dataset.

## Training Loss

![Training Loss](loss.png)

## Object Detection Output

![Predictions](predictions.png)

## Future Scope
- Real-world object detection datasets
- Multiple object detection
- Real-time image processing
- Integration with YOLO and Faster R-CNN