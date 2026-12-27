# NIMS Starrydata2 High-ZT Thermoelectric Prediction

## Overview
End-to-end, leak-free machine learning pipeline predicting experimental thermoelectric figure of merit (ZT) and classifying high-performing materials (ZT >= 1.0) using the NIMS Starrydata2 processed dataset (6,197 training rows, 1,803 blind-test rows).

## Dependencies
Install all required libraries with:
```bash
pip install pandas numpy scikit-learn xgboost lightgbm catboost matplotlib seaborn scipy
