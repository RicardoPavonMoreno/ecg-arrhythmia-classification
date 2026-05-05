# ECG Arrhythmia Classification using Deep Learning

This repository contains the code and resources developed for my Bachelor’s Thesis, focused on automatic ECG arrhythmia classification using deep learning techniques.

The project compares several neural network architectures applied to ECG data:

- 2D CNN based on image representations of ECG signals.
- 1D CNN adapted to raw ECG signal sequences.
- LSTM model for temporal signal analysis.
- Hybrid CNN1D-LSTM architecture combining convolutional and recurrent layers.

## Project Overview

The main objective of this work is to evaluate different deep learning strategies for ECG arrhythmia classification under a common experimental framework. The comparison includes preprocessing, model training, validation, testing and performance evaluation using standard classification metrics.

## Architectures

### CNN2D

A two-dimensional convolutional neural network approach based on ECG image representations.

### CNN1D

A one-dimensional convolutional architecture designed to process ECG signals directly as temporal sequences.

### LSTM

A recurrent neural network approach focused on the temporal dependencies present in ECG signals.

### Hybrid CNN1D-LSTM

A hybrid architecture that combines convolutional feature extraction with recurrent temporal modelling.

## Metrics

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- AUC
- Confusion matrices
- ROC curves

## Repository Database

This project is based on ECG data from the Chapman-Shaoxing database. The dataset is not included in this repository due to its size.

Ricardo Pavón Moreno
Bachelor’s Degree in Computer Engineering
University of Huelva
