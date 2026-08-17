# Time Series Prediction with Deep Learning Models

Comparison of **1D-CNN** vs **Temporal Convolutional Network (TCN)** architectures for time series forecasting of complex waveforms, implemented with TensorFlow/Keras and `keras-tcn`.

## Overview

The project predicts the next value in a synthetic waveform sequence given a sliding window of the previous 50 timesteps (50 in / 1 out). Two deep learning architectures are trained on identical data and evaluated using MSE and MAE:

- **1D-CNN:** Two stacked Conv1D + MaxPooling1D blocks followed by a dense head.
- **TCN:** Dilated causal convolutions at multiple dilation rates `[1, 2, 4, 8, 16]`, with residual connections and dropout.

## Repository Structure

```
├── notebooks/
│   └── time_series_prediction_cnn_vs_tcn.ipynb   # Full training & evaluation pipeline
├── requirements.txt
└── README.md
```

## Methodology

1. **Data generation** — a custom generator builds complex waveforms by composing multiple sinusoidal components with configurable noise (gaussian noise, adjustable amplitude/frequency).
2. **Sliding window** — sequences of 50 timesteps are created with a 1-step prediction target.
3. **Train/validation/test split** — 70/15/15 with a fixed random seed for reproducibility.
4. **Training** — early stopping (patience 10, restore best weights) and dropout regularization to prevent overfitting.
5. **Evaluation** — MSE and MAE on the held-out test set, plus visual comparison of true vs predicted waveforms.

## Results

TCN with dilated causal convolutions outperformed the 1D-CNN on the test set (lower MSE and MAE).

## Requirements

See `requirements.txt`:

- `tensorflow`
- `keras-tcn`
- `numpy`
- `matplotlib`
- `scikit-learn`