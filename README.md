# Hybrid Model for Leaf Disease Detection (CNN + YOLOv8s)

This project provides a highly accurate hybrid pipeline for detecting and classifying plant leaf diseases. It combines a Convolutional Neural Network (CNN) for image-level classification with YOLOv8s for precise object detection and bounding box extraction. 

## 🚀 Features

- **Hybrid Architecture:** Uses **EfficientNetV2S** for robust whole-image classification and **YOLOv8s** for localizing disease spots on the leaves.
- **High Accuracy Target:** Aimed at achieving 99.5+% classification and detection accuracy.
- **Low VRAM Optimization:** Specifically optimized to run on entry-level GPUs like the **NVIDIA GTX 1650 (4GB VRAM)**. Includes custom memory growth limiters, manual garbage collection, mixed precision (AMP), and optimized batch sizes to prevent Kernel Out-Of-Memory (OOM) crashes in both TensorFlow and PyTorch.
- **Multi-Class Detection:** Trained to detect and classify multiple plant diseases including:
  - Corn Common Rust
  - Peach Bacterial Spot
  - Strawberry Leaf Scorch
  - Tomato Late Blight

## 📂 Project Structure

- `hybrid_model.ipynb`: The main Jupyter Notebook containing the data pipeline, CNN model training, YOLOv8s training, and the final hybrid inference script.
- `create_notebook.py`: Python script used to programmatically generate the `hybrid_model.ipynb` notebook.
- `backend/`: Application backend (Flask/FastAPI - if applicable).
- `frontend/`: Application frontend UI.
- `train/`, `valid/`, `test/`: Dataset directories containing images and YOLO format `.txt` label files.
- `data.yaml`: Dataset configuration file required by YOLOv8.

## 🛠️ Requirements & Installation

Ensure you have Python 3.8+ installed. You can install the required dependencies using pip:

```bash
pip install tensorflow opencv-python pandas numpy matplotlib
pip install ultralytics  # For YOLOv8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118 # Or your appropriate CUDA version
```

## 🧠 Model Architecture

### 1. CNN Classification (EfficientNetV2S)
The model uses a pre-trained `EfficientNetV2S` backbone (pretrained on ImageNet) and applies Transfer Learning. The dataset's image-level classes are parsed directly from the YOLO `.txt` files. Data augmentation is heavily utilized to ensure robustness.

**Training Process:**
- **Phase 1 (Warm-up):** Trains the dense top-layers with a higher learning rate while the base model is frozen.
- **Phase 2 (Fine-tuning):** Unfreezes the base model and fine-tunes the entire network using a very small learning rate to push the accuracy beyond 99.5%.

### 2. YOLOv8s Object Detection
The project utilizes Ultralytics YOLOv8s (`yolov8s.pt`) to detect the spatial location of the diseases on the leaf. It trains natively on the provided `data.yaml` configuration.

### 3. Hybrid Inference
During inference, an image is passed to both models:
1. The CNN predicts the overall disease class and confidence score.
2. The YOLO model draws bounding boxes around the symptomatic regions.
Both outputs are combined into a single, comprehensive visual result.

## 🏃 How to Run

1. Clone the repository and navigate to the project directory.
2. Ensure your dataset is correctly placed in the `train`, `valid`, and `test` folders, alongside the `data.yaml` file.
3. Open `hybrid_model.ipynb` in Jupyter Notebook or JupyterLab.
4. Run all cells sequentially. The notebook will automatically manage GPU memory, train both models, and display a hybrid inference output on a random test image.
