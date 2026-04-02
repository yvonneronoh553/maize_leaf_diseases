# Maize Leaf Disease Detection (AI Project)

An AI-powered system for detecting maize leaf diseases using deep learning (PyTorch).

##  Overview
This project uses a Convolutional Neural Network (MobileNetV2) to classify maize leaves into four categories:
- Healthy
- Leaf Blight
- Leaf Spot
- Rust

The goal is to support early disease detection for smallholder farmers.

---

## Model
- Architecture: MobileNetV2 (Transfer Learning)
- Framework: PyTorch
- Training Accuracy: ~91%
- Validation Accuracy: ~89%

---

## Project Structure
maize_leaf_diseases/
│
├── src/
│ ├── dataset.py
│ ├── model.py
│ ├── train.py
│ ├── split_data.py
│
├── data/ (ignored)
├── venv/ (ignored)
├── .gitignore
└── README.md

## Setup

```bash
git clone https://github.com/yvonneronoh553/maize_leaf_diseases.git
cd maize_leaf_diseases

python -m venv venv
venv\Scripts\activate

pip install torch torchvision

```

## Inference

Run prediction on an image:

```bash
python src/predict.py path_to_image.jpg

 ```

 ## Web App (Streamlit)

Run the app locally:

```bash
streamlit run app.py
```