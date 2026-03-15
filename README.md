# EcoVision

EcoVision is a transformer-based computer vision system designed to detect waste related interactions in images. The project focuses on identifying environmental actions such as placing trash into bins using a modern object detection architecture built on Hugging Face Transformers.

The system leverages a real-time detection transformer model and a complete machine learning pipeline including dataset preparation, bounding box transformations, model fine-tuning, evaluation, and deployment through an interactive application.

EcoVision demonstrates how modern transformer architectures can be applied to environmental monitoring and automated visual analysis tasks.

---

# Project Overview

EcoVision is built as a complete object detection pipeline designed to detect the following classes within images:

- trash  
- bin  
- hand  
- trash_arm  
- not_trash  
- not_bin  
- not_hand  

The goal of the system is to identify interactions between humans and waste objects, enabling automated monitoring of waste disposal actions.

The architecture combines transformer-based object detection with a structured preprocessing pipeline and real-time inference capabilities.

---

# System Architecture

The project follows a structured machine learning pipeline:

```

Dataset
↓
Preprocessing
↓
Image Processor
↓
RT-DETRv2 Transformer Model
↓
Post Processing
↓
Bounding Box Filtering
↓
Visualization / Inference
↓
Deployment via Gradio

```

Each stage of the pipeline was implemented and validated independently to ensure reliability during training and inference.

---

# Model Architecture

EcoVision is built on top of the **RT-DETRv2 object detection architecture**.

Model used:

```

PekingU/rtdetr_v2_r50vd

```

Architecture details:

RT-DETRv2 (Real-Time Detection Transformer v2) combines the advantages of transformer-based detection with a convolutional backbone.

Core components:

- Transformer based detection head
- ResNet-50 visual backbone
- Query-based object prediction
- Real-time inference capability

The architecture is optimized for real-time object detection while maintaining high detection accuracy.

The model supports up to **300 object queries per image** and predicts:

- bounding boxes
- classification labels
- confidence scores

---

# Model Parameters

The RT-DETRv2 ResNet50 model contains:

- approximately **42 million parameters**
- trainable parameters across backbone and detection head
- separate optimization behavior for backbone and detection head

During fine tuning the detection head is adapted to **7 custom classes**.

---

# Dataset

The project uses a manually annotated dataset available on Hugging Face.

Dataset:

```

mrdbourke/trashify_manual_labelled_images

```

The dataset consists of images containing interactions between people, trash objects, and waste bins.

Each image contains:

- image
- bounding boxes
- category labels
- annotation metadata

Example annotation structure:

```

{
"image_id": int,
"category_id": int,
"bbox": [x, y, width, height],
"area": float,
"iscrowd": 0
}

```

Annotations follow a COCO-style format which allows compatibility with modern object detection frameworks.

---

# Bounding Box Handling

Bounding box transformations are a critical part of the pipeline.

EcoVision supports multiple bounding box formats used across different stages of the detection pipeline.

### Initial Dataset Format

```

XYWH (absolute coordinates)

```

Where:

- X = top left x coordinate
- Y = top left y coordinate
- W = width
- H = height

This format originates from the **COCO dataset specification**.

---

### Preprocessing Stage

During preprocessing bounding boxes are converted to:

```

CXCYWH (normalized)

```

Where:

- CX = center x
- CY = center y
- W = width
- H = height

This format is used internally by the RT-DETR architecture.

---

### Model Output

The model predicts bounding boxes in:

```

CXCYWH normalized

```

These predictions must then be transformed into pixel coordinates for visualization.

---

### Post Processing

After inference the predictions are converted to:

```

XYXY (absolute)

```

Where:

- X1 = left coordinate
- Y1 = top coordinate
- X2 = right coordinate
- Y2 = bottom coordinate

This format is required for:

- visualization
- evaluation metrics
- plotting detection results

---

# Bounding Box Transformation Pipeline

```

Dataset Annotation
XYWH absolute
↓
Preprocessing
CXCYWH normalized
↓
Model Prediction
CXCYWH normalized
↓
Post Processing
XYXY absolute

```

Correct handling of bounding box formats is essential for accurate detection and evaluation.

Incorrect coordinate conversions can lead to incorrect model training or misaligned predictions.

---

# Data Preprocessing Pipeline

EcoVision implements a structured preprocessing system using Hugging Face image processors.

Key preprocessing steps:

1. Convert annotations to COCO format
2. Normalize bounding boxes
3. Resize images to model input resolution
4. Convert images to tensor format
5. Batch samples for GPU processing

Images are resized to:

```

640 × 640

```

which matches the expected input resolution for RT-DETRv2.

---

# Hugging Face Tooling

EcoVision relies heavily on the Hugging Face ecosystem.

Libraries used:

### Transformers

Used for:

- loading pretrained RT-DETRv2 models
- model fine tuning
- inference pipelines
- training via Trainer API

### Datasets

Used for:

- loading the Trashify dataset
- dataset splitting
- dataset transformations
- memory efficient data handling using Apache Arrow

### Accelerated Training

Training was executed using **Google Colab GPU environments**.

Typical environment:

```

Tesla T4 GPU
CUDA acceleration
Mixed precision training (fp16)

```

This allowed efficient transformer training within the notebook environment.

### Torchmetrics

Used for evaluation metrics including:

- Mean Average Precision (mAP)
- Mean Average Recall (mAR)

These metrics are standard for object detection evaluation.

### PyCOCO Tools

Used for handling COCO style annotations and compatibility with object detection pipelines.

---

# Training Pipeline

The model was trained using the Hugging Face Trainer API.

Training configuration included:

Batch size:

```

2

```

Learning rate:

```

1e-4

```

Weight decay:

```

0.0001

```

Warmup ratio:

```

0.05

```

Epochs:

```

2

```

Mixed precision training was enabled to improve training speed and reduce GPU memory usage.

---

# Dataset Splitting

The dataset was split into three partitions:

```

Training set
Validation set
Test set

```

Split ratio:

```

Train: 70%
Validation: 15%
Test: 15%

```

This ensures proper model evaluation and prevents data leakage.

---

# Evaluation Metrics

The model is evaluated using the **Mean Average Precision (mAP)** metric which is standard for object detection.

Metrics computed include:

- mAP overall
- mAP per class
- mAR (Mean Average Recall)
- class specific performance metrics

These metrics provide insight into how well the model performs across different object categories.

---

# Inference Pipeline

Inference follows a structured workflow.

```

Image
↓
Image Processor
↓
Transformer Model
↓
Post Processing
↓
Bounding Box Filtering
↓
Visualization

```

Predictions include:

- bounding box coordinates
- predicted class labels
- confidence scores

Detection thresholds can be adjusted to filter low confidence predictions.

---

# Deployment

EcoVision includes an interactive application built using **Gradio**.

The application allows users to:

- upload images
- run object detection
- visualize bounding boxes
- inspect detection confidence scores

The demo is deployed through **Hugging Face Spaces**, enabling public access to the model without requiring local setup.

Deployment components:

```

Gradio interface
Model loading
Prediction pipeline
Visualization layer

```

---

# Hugging Face Hub Integration

The trained model can be pushed directly to the Hugging Face Hub.

Benefits include:

- versioned model storage
- easy sharing
- reproducible inference
- integration with Spaces

---

# Repository Structure

```

EcoVision
│
├── notebooks
│   training and experimentation code
│
├── models
│   saved model checkpoints
│
├── demos
│   gradio application for model inference
│
├── utils
│   preprocessing and helper functions
│
└── README.md

```

---

# Applications

EcoVision demonstrates how transformer-based object detection systems can be applied to environmental monitoring scenarios.

Potential applications include:

- automated waste detection
- environmental monitoring systems
- smart city waste management
- robotics based cleanup systems
- visual inspection systems

---

# Future Improvements

Possible extensions include:

- larger dataset training
- additional waste categories
- data augmentation pipelines
- edge device optimization
- improved detection latency

---

# Author

Anubhav Karki