# ResNet50 CIFAR-10 Workload

## Overview
This workload implements ResNet50 adapted for the CIFAR-10
image classification dataset.

## Model
- Architecture: ResNet50
- Dataset: CIFAR-10
- Number of classes: 10
- Input image size: 32x32 RGB
- Training framework: PyTorch

## Components

- `src/model.py`: ResNet50 model definition.
- `src/data_loader.py`: CIFAR-10 dataset loading and preprocessing.
- `src/train.py`: Model training.
- `src/evaluate.py`: Model evaluation.
- `configs/workload.yaml`: Workload configuration.
- `scripts/download_dataset.py`: Dataset download utility.

## Environment

Python 3.13
PyTorch 2.14.1
Torchvision 0.29.1
CUDA 13.0

## Dataset

CIFAR-10 contains 50,000 training images and
10,000 testing images across 10 classes.

Dataset files are not included in this repository.
