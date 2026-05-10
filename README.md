# Lung Sound Classifier System

<p align="center">
  <img src="images\user-interface.png" alt="Lung Sound Classifier UI" width="100%">
</p>

<p align="center">
  <b>Deep Learning Based Lung Sound Classification System</b>
</p>

---

# Table of Contents

<ul>
  <li><a href="#overview">Overview</a></li>
  <li><a href="#system-components">System Components</a></li>
  <li><a href="#requirements">Requirements</a></li>
  <li><a href="#dependencies">Dependencies</a></li>
  <li><a href="#setup-and-installation">Setup and Installation</a></li>
  <li><a href="#quick-start-guide">Quick Start Guide</a></li>
  <li><a href="#detailed-documentation">Detailed Documentation</a></li>
  <li><a href="#technical-information">Technical Information</a></li>
  <li><a href="#feature-extraction">Feature Extraction</a></li>
  <li><a href="#model-architectures">Model Architectures</a></li>
  <li><a href="#performance-metrics">Performance Metrics</a></li>
  <li><a href="#common-issues">Common Issues</a></li>
  <li><a href="#medical-disclaimer">Medical Disclaimer</a></li>
  <li><a href="#acknowledgements">Acknowledgements</a></li>
  <li><a href="#authors">Authors</a></li>
</ul>

---

# Overview

This comprehensive system uses Deep Learning techniques to classify lung sounds into three major respiratory categories:

- Normal
- Asthma
- COPD

The project provides a complete end-to-end pipeline for:

- Data Preparation
- Audio Feature Extraction
- Deep Learning Model Training
- Model Evaluation
- Model Testing
- Streamlit Web Application Deployment

The application allows users to upload lung sound recordings and receive:

- Predicted respiratory condition
- Confidence score
- Waveform visualization
- Spectrogram analysis
- Probability distribution
- Audio interpretation

---

# System Components

## 1. Data Preparation

The data preparation module performs:

- Audio preprocessing
- Noise handling
- Feature extraction
- Dataset generation
- Data normalization
- Label encoding

Main Features:

- Extract features from lung sound recordings
- Download sample data from the KUCH dataset
- Prepare datasets for model training
- Process multiple audio formats

---

## 2. Model Training

The training module supports:

- Deep Learning model training
- Data augmentation
- Early stopping
- Model checkpointing
- Validation monitoring
- Performance tracking

Training Features:

- Train neural network architectures
- Improve model generalization
- Handle imbalanced datasets
- Evaluate training performance

---

## 3. Model Testing

The testing module allows users to:

- Test trained models
- Analyze unseen lung sound recordings
- Generate confidence scores
- Process audio files in batch mode

Visualization Features:

- Waveform visualization
- Spectrogram visualization
- Prediction graphs
- Class probability distribution

---

## 4. Web Application

The Streamlit-based web application provides:

- Upload and analyze lung sound files
- Interactive user interface
- Real-time predictions
- Audio playback support
- Medical interpretation display

Supported Formats:

```txt
.wav
.mp3
.ogg
.flac
.m4a
```

Application Features:

- Drag and drop upload
- Audio preview player
- Prediction confidence
- Disease probability analysis
- Clean UI design

---

# Requirements

## Software Requirements

| Requirement | Version |
|---|---|
| Python | 3.8 or Higher |
| pip | Latest Version |
| Streamlit | Supported |
| TensorFlow | Supported |

---

## Hardware Recommendations

| Hardware | Recommendation |
|---|---|
| CPU | Multi-core Processor |
| RAM | 8GB Minimum |
| Storage | 1GB+ |
| GPU | Optional but Recommended |

---

# Dependencies

## Core Dependencies

```txt
numpy
tensorflow
scikit-learn
librosa
pywavelets
joblib
```

Purpose:

- Numerical computation
- Deep learning
- Audio feature extraction
- Wavelet decomposition
- Model serialization

---

## Visualization and UI

```txt
matplotlib
streamlit
scipy
Pillow
```

Used For:

- Plotting graphs
- Streamlit UI
- Signal processing
- Image handling

---

## Optional Dependencies

```txt
pandas
tqdm
requests
```

Used For:

- Data processing
- Progress bars
- Dataset downloading

---

# Setup and Installation

## Step 1: Clone Repository

```bash
git clone <repository-link>
cd lung-sound-classifier
```

---

## Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Step 3: Windows Batch Files

| File | Purpose |
|---|---|
| download_sample_data.bat | Download sample dataset |
| prepare_data.bat | Extract features |
| train_model.bat | Train model |
| test_model.bat | Test trained model |
| run_app.bat | Run Streamlit application |

---

## Step 4: Required Files

Required prediction files:

```txt
lung_sound_model_best.keras
scaler.pkl
```

These files are necessary for prediction.

---

# Quick Start Guide

## 1. Download Sample Dataset

```bash
download_sample_data.bat
```

Downloads a subset of the KUCH dataset.

---

## 2. Prepare Dataset

```bash
prepare_data.bat
```

Extracts acoustic features from lung sound recordings.

---

## 3. Train Model

```bash
train_model.bat
```

Starts model training process.

---

## 4. Test Model

```bash
test_model.bat
```

Tests trained model on unseen audio files.

---

## 5. Run Streamlit Application

```bash
run_app.bat
```

Or directly run:

```bash
streamlit run app.py
```

Open browser:

```txt
http://localhost:8501
```

---

# Detailed Documentation

## Data Preparation

The preparation pipeline includes:

- Audio loading
- Resampling
- Noise handling
- Feature extraction
- Dataset balancing
- Feature normalization

Supported audio formats:

```txt
.wav
.mp3
.ogg
.flac
.m4a
```

---

## Model Training

Supported Deep Learning architectures:

- CNN + BiLSTM
- CNN + BiGRU
- BiGRU + Attention
- Ensemble Model

Additional training features:

- Data augmentation
- Class weighting
- Early stopping
- Checkpoint saving

---

## Model Testing

The testing module supports:

- Single audio testing
- Batch testing
- Probability analysis
- Spectrogram visualization
- Waveform display

Usage:

```bash
python test_model.py --audio_path <path> --model_path <model_path> --scaler_path <scaler_path>
```

---

# Technical Information

# Feature Extraction

The system extracts advanced acoustic features including:

- MFCC Features
- Delta Features
- Delta-Delta Features
- Mel Spectrogram
- Fourier-Bessel Entropy
- Wavelet Features
- Spectral Features
- Sequence Features
- Fourier-Bessel Coefficients

---

# Model Architectures

## Model 1: CNN + BiLSTM

Features:

- Extracts spatial features
- Learns temporal dependencies
- Strong sequential learning

---

## Model 2: CNN + BiGRU

Features:

- Faster training
- Efficient sequence modeling
- Reduced computational cost

---

## Model 3: BiGRU + Attention

Features:

- Attention mechanism
- Focuses on important sound regions
- Improves contextual learning

---

## Model 4: Ensemble Model

Features:

- Combines multiple models
- Improves accuracy
- Enhances stability
- Better generalization

---

# Performance Metrics

Models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

Evaluation helps measure:

- Classification quality
- Prediction reliability
- Model robustness

---

# Common Issues

## 1. Missing Model Files

Solutions:

```bash
train_model.bat
```

Ensure:

- Model file exists
- Scaler file exists
- Correct file paths are used

---

## 2. Unsupported Audio Format

Supported formats:

```txt
.wav
.mp3
.ogg
.flac
.m4a
```

Convert unsupported files using audio converters.

---

## 3. Memory Errors During Training

Possible solutions:

- Reduce batch size
- Use smaller dataset
- Close background applications
- Use GPU acceleration

---

## 4. Streamlit App Not Opening

Try:

```bash
streamlit run app.py
```

Ensure Streamlit is installed properly.

---

# Medical Disclaimer

This project is developed for:

- Educational purposes
- Research purposes
- Learning Deep Learning applications

This system should NOT be used as a replacement for professional medical diagnosis.

Predictions generated by the model are based on learned patterns from training data and may not always be accurate.

Always consult a qualified healthcare professional for medical advice and diagnosis.

---

# Acknowledgements

Special thanks to:

- KUCH Dataset
- TensorFlow
- Keras
- Streamlit
- Librosa
- Open Source Contributors

---

# Authors

## Numita Sahu

Deep Learning and AI Research Project