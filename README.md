---
title: BioHub 3D Cell Tracking
emoji: 🔬
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 4.19.2
app_file: app.py
pinned: false
license: mit
---

# 🔬 BioHub - 3D Cell Tracking & Lineage Reconstruction During Development

A high-performance pipeline and experimental suite for 3D cell tracking, division detection, and lineage graph reconstruction in developmental microscopy datasets.

---

## 📌 Features & Architecture

- **Graph-based Cell Tracking**: Implements efficient graph building from spatial coordinate point predictions.
- **Lineage Division Detection**: Evaluates parent-child division events and edge connections across consecutive frames.
- **Offline Evaluation Metric Proxy**: Local scoring engine that matches predictions against Ground Truth graph structures.
- **Gradio Interactive App**: Simple web interface for running inference and visualising tracks.

---

## 📁 Repository Structure

```text
├── app.py                # Hugging Face Gradio Space Web App Entry Point
├── biohub/               # Core tracking & feature extraction modules
├── configs/              # Experiment configuration files
├── experimental/         # Experimental model variants and research scripts
├── kaggle_pkg/           # Bundled package scripts for competition deployment
├── research/             # Notebooks, exploratory code, and prototype scripts
├── src/                  # Pipeline codebase (data loaders, models, evaluation)
├── requirements.txt      # Dependencies for HF Space
└── README.md             # Repository documentation & HF YAML metadata
```

---

## 🚀 Getting Started Locally

```bash
# Install dependencies
pip install -r requirements.txt

# Launch the interactive Gradio application locally
python app.py
```
