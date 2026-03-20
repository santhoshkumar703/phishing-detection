"""
Configuration file for the Phishing Detection System
"""
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models" / "saved_models"
LOG_DIR = BASE_DIR / "logs"

# Ensure directories exist
MODEL_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

# Model configuration
MODEL_CONFIG = {
    "random_state": 42,
    "test_size": 0.2,
    "random_forest_n_estimators": 200,
    "svm_kernel": "rbf",
    "knn_n_neighbors": 5,
    "decision_tree_max_depth": 10,
    "logistic_regression_max_iter": 1000,
    "cv_folds": 5,
}

# Neural Network configuration
NN_CONFIG = {
    "input_dim": 17,
    "hidden_layer_1": 128,
    "hidden_layer_2": 64,
    "hidden_layer_3": 32,
    "dropout_rate": 0.3,
    "output_dim": 1,
    "epochs": 50,
    "batch_size": 32,
    "validation_split": 0.2,
    "learning_rate": 0.001,
}

# API configuration
API_CONFIG = {
    "host": "0.0.0.0",
    "port": 5000,
    "debug": True,
    "workers": 4,
}

# 🔥 NEW: 17 Feature extraction configuration
FEATURE_CONFIG = {
    "url_length_threshold": 75,
    "max_domain_age_days": 365,
    "suspicious_keywords": [
        "login", "verify", "secure", "account", "update",
        "banking", "confirm", "password", "signin", "paypal",
        "ebay", "amazon", "apple", "microsoft", "google"
    ],
    "url_shorteners": [
        "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly",
        "short.link", "cutt.ly", "rebrand.ly"
    ],
}

# Logging configuration
LOG_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "file": str(LOG_DIR / "phishing_detection.log"),
}

# Agent configuration
AGENT_CONFIG = {
    "monitoring_interval": 5,
    "detection_batch_size": 10,
    "learning_interval": 3600,
}

# Dataset configuration
DATASET_CONFIG = {
    "n_samples": 10000,
    "phishing_ratio": 0.4,
    "legitimate_ratio": 0.6,
}
