# phishing-detection
"""
Phishing Detection System - Full Upgraded Version
🔥 17 New Features
📊 Improved Results with Cross Validation
🌐 Flask API Ready
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── Standard Library ──────────────────────────────────────────────────────────
import re
import json
import time
import math
import random
import threading
import queue
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

# ── Third-party ───────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, classification_report
)
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler

# ── Local ─────────────────────────────────────────────────────────────────────
from config import (
    BASE_DIR, MODEL_DIR, LOG_DIR,
    MODEL_CONFIG, NN_CONFIG, FEATURE_CONFIG,
    LOG_CONFIG, AGENT_CONFIG, DATASET_CONFIG
)
from logger import setup_logger

logger = setup_logger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# 🔥 FEATURE EXTRACTOR — 17 FEATURES (was 11)
# ══════════════════════════════════════════════════════════════════════════════

class FeatureExtractor:
    """
    Extract 17 features from URLs:
    Original 11: url_length, domain_length, has_https, has_at, has_dash,
                 has_double_slash, has_subdomain, url_entropy, dot_count,
                 special_chars, domain_age
    New 6:       has_ip_address, is_url_shortened, suspicious_keyword_count,
                 has_port, query_length, subdomain_count
    """

    @staticmethod
    def extract_features(url: str) -> dict:
        try:
            parsed = urlparse(url)
            features = {
                # ── Original 11 ──────────────────────────────────────────────
                'url_length':           len(url),
                'domain_length':        len(parsed.netloc),
                'has_https':            1 if parsed.scheme == 'https' else 0,
                'has_at':               url.count('@'),
                'has_dash':             parsed.netloc.count('-'),
                'has_double_slash':     max(url.count('//') - 1, 0),
                'has_subdomain':        1 if parsed.netloc.count('.') > 1 else 0,
                'url_entropy':          FeatureExtractor._entropy(url),
                'dot_count':            parsed.netloc.count('.'),
                'special_chars':        len(re.findall(r'[!@#$%^&*()_+=\[\]{};:\'"\\|,<>?/~`]', url)),
                'domain_age':           FeatureExtractor._simulate_domain_age(parsed.netloc),

                # ── 🔥 New 6 Features ─────────────────────────────────────────
                'has_ip_address':       FeatureExtractor._has_ip(parsed.netloc),
                'is_url_shortened':     FeatureExtractor._is_shortened(parsed.netloc),
                'suspicious_keyword':   FeatureExtractor._suspicious_keywords(url),
                'has_port':             1 if parsed.port else 0,
                'query_length':         len(parsed.query),
                'subdomain_count':      max(parsed.netloc.count('.') - 1, 0),
            }
            return features
        except Exception as e:
            logger.error(f"Feature extraction error: {e}")
            return None

    @staticmethod
    def _entropy(text: str) -> float:
        if not text:
            return 0.0
        freq = {}
        for c in text:
            freq[c] = freq.get(c, 0) + 1
        length = len(text)
        return -sum((f / length) * math.log2(f / length) for f in freq.values())

    @staticmethod
    def _simulate_domain_age(domain: str) -> int:
        random.seed(hash(domain) % 2 ** 32)
        return 1 if random.randint(1, 7300) > 365 else 0

    @staticmethod
    def _has_ip(netloc: str) -> int:
        ip_pattern = re.compile(
            r'^(\d{1,3}\.){3}\d{1,3}$'
        )
        host = netloc.split(':')[0]
        return 1 if ip_pattern.match(host) else 0

    @staticmethod
    def _is_shortened(netloc: str) -> int:
        shorteners = FEATURE_CONFIG["url_shorteners"]
        return 1 if any(s in netloc for s in shorteners) else 0

    @staticmethod
    def _suspicious_keywords(url: str) -> int:
        url_lower = url.lower()
        keywords = FEATURE_CONFIG["suspicious_keywords"]
        return sum(1 for kw in keywords if kw in url_lower)

    @staticmethod
    def feature_names() -> list:
        return [
            'url_length', 'domain_length', 'has_https', 'has_at', 'has_dash',
            'has_double_slash', 'has_subdomain', 'url_entropy', 'dot_count',
            'special_chars', 'domain_age',
            'has_ip_address', 'is_url_shortened', 'suspicious_keyword',
            'has_port', 'query_length', 'subdomain_count',
        ]


# ══════════════════════════════════════════════════════════════════════════════
# THREAT DATABASE
# ══════════════════════════════════════════════════════════════════════════════

class ThreatDatabase:
    def __init__(self):
        self.db_file = BASE_DIR / "threat_database.json"
        self.threats = self._load()

    def _load(self):
        if self.db_file.exists():
            with open(self.db_file, 'r') as f:
                return json.load(f)
        return {"threats": [], "statistics": {"total_phishing": 0, "total_legitimate": 0, "unique_domains": []}}

    def _save(self):
        data = json.loads(json.dumps(self.threats, default=str))
        with open(self.db_file, 'w') as f:
            json.dump(data, f, indent=2)

    def log_threat(self, url, threat_type, confidence, agent_name):
        self.threats["threats"].append({
            "timestamp": datetime.now().isoformat(),
            "url": url, "type": threat_type,
            "confidence": confidence, "agent": agent_name
        })
        key = "total_phishing" if threat_type == "Phishing" else "total_legitimate"
        self.threats["statistics"][key] += 1
        domain = urlparse(url).netloc
        if domain not in self.threats["statistics"]["unique_domains"]:
            self.threats["statistics"]["unique_domains"].append(domain)
        self._save()

    def get_statistics(self):
        return self.threats.get("statistics", {})

    def get_recent_threats(self, limit=10):
        return self.threats.get("threats", [])[-limit:]


# ══════════════════════════════════════════════════════════════════════════════
# DATA PROCESSOR — Updated for 17 features
# ══════════════════════════════════════════════════════════════════════════════

class DataProcessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.X_train = self.X_test = self.y_train = self.y_test = None
        self.feature_names = FeatureExtractor.feature_names()

    def generate_synthetic_dataset(self):
        logger.info("Generating synthetic phishing dataset...")
        n_phishing  = int(DATASET_CONFIG["n_samples"] * DATASET_CONFIG["phishing_ratio"])
        n_legit     = int(DATASET_CONFIG["n_samples"] * DATASET_CONFIG["legitimate_ratio"])
        data = []
        for _ in range(n_phishing):
            s = self._phishing_sample(); s['label'] = 1; data.append(s)
        for _ in range(n_legit):
            s = self._legit_sample(); s['label'] = 0; data.append(s)
        df = pd.DataFrame(data).sample(frac=1).reset_index(drop=True)
        logger.info(f"Generated {len(df)} samples ({n_phishing} phishing, {n_legit} legitimate)")
        return df

    def _phishing_sample(self):
        return {
            'url_length':           random.randint(60, 200),
            'domain_length':        random.randint(20, 60),
            'has_https':            random.choice([0, 0, 1]),
            'has_at':               random.randint(0, 2),
            'has_dash':             random.randint(1, 5),
            'has_double_slash':     random.randint(1, 3),
            'has_subdomain':        random.choice([0, 1]),
            'url_entropy':          random.uniform(3.5, 5.0),
            'dot_count':            random.randint(2, 6),
            'special_chars':        random.randint(5, 20),
            'domain_age':           0,
            # New features
            'has_ip_address':       random.choice([0, 0, 0, 1]),
            'is_url_shortened':     random.choice([0, 0, 1]),
            'suspicious_keyword':   random.randint(1, 5),
            'has_port':             random.choice([0, 0, 1]),
            'query_length':         random.randint(10, 100),
            'subdomain_count':      random.randint(1, 4),
        }

    def _legit_sample(self):
        return {
            'url_length':           random.randint(10, 80),
            'domain_length':        random.randint(5, 30),
            'has_https':            random.choice([1, 1, 1]),
            'has_at':               0,
            'has_dash':             random.randint(0, 1),
            'has_double_slash':     1,
            'has_subdomain':        random.choice([0, 1]),
            'url_entropy':          random.uniform(2.5, 4.0),
            'dot_count':            random.randint(1, 3),
            'special_chars':        random.randint(0, 5),
            'domain_age':           random.choice([0, 1]),
            # New features
            'has_ip_address':       0,
            'is_url_shortened':     0,
            'suspicious_keyword':   random.randint(0, 1),
            'has_port':             0,
            'query_length':         random.randint(0, 30),
            'subdomain_count':      random.randint(0, 2),
        }

    def prepare_data(self, df=None):
        if df is None:
            df = self.generate_synthetic_dataset()
        logger.info("Preparing data for training...")
        df = df.fillna(df.mean(numeric_only=True))
        feature_cols = [c for c in df.columns if c != 'label']
        self.feature_names = feature_cols
        X, y = df[feature_cols], df['label']
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=MODEL_CONFIG["test_size"],
            random_state=MODEL_CONFIG["random_state"], stratify=y
        )
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_test  = self.scaler.transform(self.X_test)
        logger.info(f"Data ready: {len(self.X_train)} train, {len(self.X_test)} test samples")
        return self.X_train, self.X_test, self.y_train, self.y_test

    def get_scaler(self):
        return self.scaler


# ══════════════════════════════════════════════════════════════════════════════
# 📊 MODEL TRAINER — Improved with CV + Ensemble + GradientBoosting
# ══════════════════════════════════════════════════════════════════════════════

class ModelTrainer:
    def __init__(self):
        self.models      = {}
        self.results     = {}
        self.cv_results  = {}
        self.best_model  = None
        self.best_model_name = None

    def train_all_models(self, X_train, y_train):
        logger.info("Training all models...")

        base_models = {
            'Logistic Regression': LogisticRegression(
                max_iter=MODEL_CONFIG["logistic_regression_max_iter"],
                random_state=MODEL_CONFIG["random_state"]
            ),
            'Decision Tree': DecisionTreeClassifier(
                max_depth=MODEL_CONFIG["decision_tree_max_depth"],
                random_state=MODEL_CONFIG["random_state"]
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=MODEL_CONFIG["random_forest_n_estimators"],
                random_state=MODEL_CONFIG["random_state"], n_jobs=-1
            ),
            # 🔥 New model
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=100, learning_rate=0.1,
                random_state=MODEL_CONFIG["random_state"]
            ),
            'Support Vector Machine': SVC(
                kernel=MODEL_CONFIG["svm_kernel"], probability=True,
                random_state=MODEL_CONFIG["random_state"]
            ),
            'K-Nearest Neighbors': KNeighborsClassifier(
                n_neighbors=MODEL_CONFIG["knn_n_neighbors"]
            ),
        }

        skf = StratifiedKFold(n_splits=MODEL_CONFIG["cv_folds"], shuffle=True,
                              random_state=MODEL_CONFIG["random_state"])

        for name, model in base_models.items():
            logger.info(f"Training {name}...")
            model.fit(X_train, y_train)
            self.models[name] = model

            # 📊 Cross-validation
            cv_scores = cross_val_score(model, X_train, y_train, cv=skf, scoring='f1', n_jobs=-1)
            self.cv_results[name] = {
                'cv_f1_mean': cv_scores.mean(),
                'cv_f1_std':  cv_scores.std(),
            }
            logger.info(f"{name} CV F1: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

        # 🔥 Ensemble Voting Classifier
        logger.info("Training Ensemble Voting Classifier...")
        ensemble = VotingClassifier(
            estimators=[
                ('rf',  self.models['Random Forest']),
                ('gb',  self.models['Gradient Boosting']),
                ('svm', self.models['Support Vector Machine']),
            ],
            voting='soft'
        )
        ensemble.fit(X_train, y_train)
        self.models['Ensemble (RF+GB+SVM)'] = ensemble

        logger.info(f"Training complete. {len(self.models)} models ready.")

    def evaluate_models(self, X_test, y_test):
        logger.info("Evaluating all models...")
        best_f1 = -1

        for name, model in self.models.items():
            y_pred = model.predict(X_test)
            if hasattr(model, 'predict_proba'):
                y_prob = model.predict_proba(X_test)[:, 1]
            else:
                y_prob = model.decision_function(X_test)

            acc  = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec  = recall_score(y_test, y_pred, zero_division=0)
            f1   = f1_score(y_test, y_pred, zero_division=0)
            try:
                auc = roc_auc_score(y_test, y_prob)
            except:
                auc = 0.0

            self.results[name] = {
                'accuracy': acc, 'precision': prec,
                'recall': rec, 'f1': f1, 'roc_auc': auc,
                'confusion_matrix': confusion_matrix(y_test, y_pred),
                'predictions': y_pred,
                'cv_f1_mean': self.cv_results.get(name, {}).get('cv_f1_mean', 'N/A'),
                'cv_f1_std':  self.cv_results.get(name, {}).get('cv_f1_std', 'N/A'),
            }
            logger.info(f"{name} — Acc:{acc:.4f}  F1:{f1:.4f}  AUC:{auc:.4f}")

            if f1 > best_f1:
                best_f1 = f1
                self.best_model_name = name
                self.best_model = model

        logger.info(f"Best model: {self.best_model_name} (F1: {best_f1:.4f})")
        return self.results

    def get_results_dataframe(self) -> pd.DataFrame:
        rows = []
        for name, m in self.results.items():
            cv_mean = f"{m['cv_f1_mean']:.4f}" if isinstance(m['cv_f1_mean'], float) else "N/A"
            cv_std  = f"{m['cv_f1_std']:.4f}"  if isinstance(m['cv_f1_std'],  float) else "N/A"
            rows.append({
                'Model':      name,
                'Accuracy':   f"{m['accuracy']:.4f}",
                'Precision':  f"{m['precision']:.4f}",
                'Recall':     f"{m['recall']:.4f}",
                'F1-Score':   f"{m['f1']:.4f}",
                'ROC-AUC':    f"{m['roc_auc']:.4f}",
                'CV-F1 Mean': cv_mean,
                'CV-F1 Std':  cv_std,
            })
        return pd.DataFrame(rows)

    def get_feature_importance(self, feature_names: list) -> pd.DataFrame:
        """Get feature importance from Random Forest"""
        rf = self.models.get('Random Forest')
        if rf and hasattr(rf, 'feature_importances_'):
            importance = pd.DataFrame({
                'Feature':    feature_names,
                'Importance': rf.feature_importances_
            }).sort_values('Importance', ascending=False)
            return importance
        return pd.DataFrame()

    def save_models(self):
        for name, model in self.models.items():
            path = MODEL_DIR / f"{name.replace(' ', '_').replace('(', '').replace(')', '').replace('+', '_').lower()}.pkl"
            joblib.dump(model, path)
            logger.info(f"Saved {name} → {path}")

    def load_models(self):
        for f in MODEL_DIR.glob("*.pkl"):
            name = f.stem.replace('_', ' ').title()
            self.models[name] = joblib.load(f)
            logger.info(f"Loaded {name}")


# ══════════════════════════════════════════════════════════════════════════════
# NEURAL NETWORK
# ══════════════════════════════════════════════════════════════════════════════

class PhishingNeuralNetwork:
    def __init__(self):
        self.model = None
        self.history = None
        self.test_results = None

    def build_model(self, input_dim=None):
        try:
            import tensorflow as tf
            from tensorflow import keras
            from tensorflow.keras import layers, Sequential
        except ImportError:
            logger.warning("TensorFlow not installed. Skipping neural network.")
            return

        if input_dim is None:
            input_dim = NN_CONFIG["input_dim"]

        self.model = Sequential([
            layers.Input(shape=(input_dim,)),
            layers.Dense(NN_CONFIG["hidden_layer_1"], activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(NN_CONFIG["dropout_rate"]),
            layers.Dense(NN_CONFIG["hidden_layer_2"], activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(NN_CONFIG["dropout_rate"]),
            layers.Dense(NN_CONFIG["hidden_layer_3"], activation='relu'),
            layers.Dropout(NN_CONFIG["dropout_rate"] / 2),
            layers.Dense(NN_CONFIG["output_dim"], activation='sigmoid')
        ])

        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=NN_CONFIG["learning_rate"]),
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall(),
                     tf.keras.metrics.AUC()]
        )
        logger.info("Neural network built successfully (3 hidden layers + BatchNorm)")

    def train(self, X_train, y_train, X_val=None, y_val=None):
        if self.model is None:
            return None
        try:
            from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
        except ImportError:
            return None

        callbacks = [
            EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=0),
        ]
        validation_data  = (X_val, y_val) if X_val is not None else None
        validation_split = None if X_val is not None else NN_CONFIG["validation_split"]

        self.history = self.model.fit(
            X_train, y_train,
            epochs=NN_CONFIG["epochs"],
            batch_size=NN_CONFIG["batch_size"],
            validation_split=validation_split,
            validation_data=validation_data,
            callbacks=callbacks, verbose=1
        )
        logger.info("Neural network training complete")
        return self.history

    def evaluate(self, X_test, y_test):
        if self.model is None:
            return {k: 0 for k in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']}
        y_prob = self.model.predict(X_test).flatten()
        y_pred = (y_prob > 0.5).astype(int)
        result = {
            'accuracy':  accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall':    recall_score(y_test, y_pred, zero_division=0),
            'f1':        f1_score(y_test, y_pred, zero_division=0),
            'roc_auc':   roc_auc_score(y_test, y_prob) if len(set(y_test)) > 1 else 0.0,
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'predictions': y_pred,
        }
        self.test_results = result
        logger.info(f"NN Accuracy:{result['accuracy']:.4f}  F1:{result['f1']:.4f}  AUC:{result['roc_auc']:.4f}")
        return result

    def predict(self, X):
        if self.model is None:
            n = len(X)
            return np.zeros(n, dtype=int), np.zeros(n)
        proba = self.model.predict(X, verbose=0).flatten()
        return (proba > 0.5).astype(int), proba

    def predict_single(self, features):
        if self.model is None:
            return 0, 0.5
        X = np.array(features).reshape(1, -1)
        prob = float(self.model.predict(X, verbose=0)[0][0])
        return (1 if prob > 0.5 else 0), prob

    def save_model(self):
        if self.model:
            p = MODEL_DIR / "neural_network_model.h5"
            self.model.save(p)
            logger.info(f"NN saved → {p}")

    def load_model(self):
        try:
            from tensorflow import keras
            p = MODEL_DIR / "neural_network_model.h5"
            self.model = keras.models.load_model(p)
            logger.info(f"NN loaded ← {p}")
        except Exception as e:
            logger.warning(f"Could not load NN: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# AGENTS
# ══════════════════════════════════════════════════════════════════════════════

class BaseAgent(ABC):
    def __init__(self, name):
        self.name = name
        self.observations = []
        self.decisions    = []
        self.actions      = []

    @abstractmethod
    def observe(self, data): pass
    @abstractmethod
    def think(self):         pass
    @abstractmethod
    def act(self):           pass

    def _log_observation(self, o): self.observations.append(o); logger.debug(f"{self.name}: Observed {o}")
    def _log_decision(self,    d): self.decisions.append(d);    logger.debug(f"{self.name}: Decision {d}")
    def _log_action(self,      a): self.actions.append(a);      logger.info(f"{self.name}: Action {a}")


class MonitoringAgent(BaseAgent):
    def __init__(self):
        super().__init__("MonitoringAgent")
        self.url_queue     = queue.Queue()
        self.running       = False
        self.urls_monitored = 0

    def observe(self, url):
        self._log_observation(f"New URL: {url}")
        self.url_queue.put(url)

    def think(self):
        if not self.url_queue.empty():
            url = self.url_queue.get()
            return {'url': url, 'action': 'FORWARD_TO_DETECTION',
                    'priority': 'HIGH' if len(url) > 100 else 'NORMAL'}
        return None

    def act(self):
        d = self.think()
        if d:
            self.urls_monitored += 1
            self._log_action(f"Queued URL: {d['url']}")
            return d
        return None

    def get_monitoring_stats(self):
        return {'agent_name': self.name, 'urls_monitored': self.urls_monitored,
                'queue_size': self.url_queue.qsize(), 'running': self.running}


class DetectionAgent(BaseAgent):
    def __init__(self, ml_model=None, nn_model=None, scaler=None):
        super().__init__("DetectionAgent")
        self.ml_model  = ml_model
        self.nn_model  = nn_model
        self.scaler    = scaler
        self.current_url = None
        self.urls_detected = self.phishing_count = self.legitimate_count = 0

    def observe(self, url):
        self._log_observation(f"Analyzing: {url}")
        self.current_url = url

    def think(self):
        features = FeatureExtractor.extract_features(self.current_url)
        if not features:
            return None

        fv = [features[k] for k in FeatureExtractor.feature_names()]
        X  = np.array(fv).reshape(1, -1)
        if self.scaler:
            X = self.scaler.transform(X)

        preds, probs = [], []

        if self.ml_model:
            ml_pred = self.ml_model.predict(X)[0]
            ml_prob = (self.ml_model.predict_proba(X)[0][1]
                       if hasattr(self.ml_model, 'predict_proba')
                       else abs(self.ml_model.decision_function(X)[0]))
            preds.append(ml_pred); probs.append(ml_prob)

        if self.nn_model:
            nn_pred, nn_prob_arr = self.nn_model.predict(X)
            preds.append(int(nn_pred[0])); probs.append(float(nn_prob_arr[0]))

        if not preds:
            preds, probs = [0], [0.5]

        final_pred = 1 if np.mean(preds) > 0.5 else 0
        final_conf = float(np.mean(probs))

        decision = {
            'url': self.current_url,
            'prediction': final_pred,
            'confidence': final_conf,
            'classification': 'Phishing' if final_pred == 1 else 'Legitimate',
            'features': features,
        }
        self._log_decision(decision)
        return decision

    def act(self):
        d = self.think()
        if d:
            self.urls_detected += 1
            if d['prediction'] == 1:
                self.phishing_count += 1
            else:
                self.legitimate_count += 1
            self._log_action(f"{d['classification']} ({d['confidence']:.2%})")
            return d
        return None

    def get_detection_stats(self):
        pct = f"{self.phishing_count / self.urls_detected * 100:.1f}%" if self.urls_detected else "0%"
        return {'agent_name': self.name, 'urls_detected': self.urls_detected,
                'phishing_detected': self.phishing_count,
                'legitimate_detected': self.legitimate_count,
                'phishing_percentage': pct}


class PreventionAgent(BaseAgent):
    def __init__(self):
        super().__init__("PreventionAgent")
        self.threat_db       = ThreatDatabase()
        self.blocked_urls    = []
        self.warning_messages = []
        self.current_result  = None

    def observe(self, result):
        self._log_observation(f"Result: {result}")
        self.current_result = result

    def think(self):
        action = 'BLOCK' if self.current_result['prediction'] == 1 else 'ALLOW'
        d = {'action': action, 'url': self.current_result['url'],
             'confidence': self.current_result['confidence']}
        self._log_decision(d)
        return d

    def act(self):
        d = self.think()
        threat_type = 'Phishing' if d['action'] == 'BLOCK' else 'Legitimate'
        self.threat_db.log_threat(d['url'], threat_type, d['confidence'], self.name)

        if d['action'] == 'BLOCK':
            self.blocked_urls.append(d['url'])
            warning = self._warning(d['url'], d['confidence'])
            self.warning_messages.append(warning)
            self._log_action(f"BLOCKED: {d['url']}")
            return {'status': 'blocked', 'url': d['url'], 'warning': warning, 'confidence': d['confidence']}
        else:
            self._log_action(f"ALLOWED: {d['url']}")
            return {'status': 'allowed', 'url': d['url'], 'confidence': d['confidence']}

    def _warning(self, url, conf):
        level = 'HIGH' if conf > 0.8 else 'MEDIUM' if conf > 0.6 else 'LOW'
        return (f"\n⚠️  PHISHING ALERT [{level}] — {conf:.2%} confidence\n"
                f"URL: {url}\nStatus: BLOCKED ✗\n")

    def get_blocked_urls(self):   return self.blocked_urls
    def get_prevention_stats(self):
        return {'agent_name': self.name, 'urls_blocked': len(self.blocked_urls),
                'warnings_generated': len(self.warning_messages)}


class LearningAgent(BaseAgent):
    def __init__(self, model_trainer=None, data_processor=None):
        super().__init__("LearningAgent")
        self.model_trainer   = model_trainer
        self.data_processor  = data_processor
        self.collected_data  = []
        self.retraining_count = 0
        self.running         = False

    def observe(self, data):
        self._log_observation(f"New data: {data}")
        self.collected_data.append(data)

    def think(self):
        d = {'data_collected': len(self.collected_data),
             'action': 'RETRAIN' if len(self.collected_data) >= 100 else 'WAIT',
             'timestamp': time.time()}
        self._log_decision(d)
        return d

    def act(self):
        d = self.think()
        if d['action'] == 'RETRAIN' and self.model_trainer:
            self._log_action("Retraining with new data...")
            self.retraining_count += 1
            self.collected_data = []
            return {'status': 'retraining', 'count': self.retraining_count}
        return {'status': 'waiting', 'data_collected': len(self.collected_data)}

    def get_learning_stats(self):
        return {'agent_name': self.name, 'data_collected': len(self.collected_data),
                'retraining_count': self.retraining_count, 'running': self.running}


class EmailAgent(BaseAgent):
    def __init__(self, detection_agent=None):
        super().__init__("EmailAgent")
        self.detection_agent  = detection_agent
        self.current_email    = None
        self.emails_processed = 0
        self.urls_extracted   = 0
        self.suspicious_emails = []

    def observe(self, email):
        self._log_observation("Processing email...")
        self.current_email = email

    def think(self):
        urls = re.findall(r'https?://[^\s]+', self.current_email)
        d = {'urls_found': len(urls), 'urls': urls}
        self._log_decision(d)
        return d

    def act(self):
        analysis = self.think()
        self.emails_processed += 1
        results = {'email_id': self.emails_processed,
                   'urls_found': analysis['urls_found'], 'url_results': []}
        for url in analysis['urls']:
            self.urls_extracted += 1
            if self.detection_agent:
                self.detection_agent.observe(url)
                dr = self.detection_agent.act()
                results['url_results'].append({
                    'url': url, 'classification': dr['classification'], 'confidence': dr['confidence']
                })
                if dr['classification'] == 'Phishing':
                    self.suspicious_emails.append({'email_id': self.emails_processed,
                                                   'url': url, 'confidence': dr['confidence']})
                    self._log_action(f"SUSPICIOUS URL in email: {url}")
        return results

    def get_email_stats(self):
        return {'agent_name': self.name, 'emails_processed': self.emails_processed,
                'urls_extracted': self.urls_extracted,
                'suspicious_emails': len(self.suspicious_emails)}


# ══════════════════════════════════════════════════════════════════════════════
# PHISHING DETECTION SYSTEM
# ══════════════════════════════════════════════════════════════════════════════

class PhishingDetectionSystem:
    def __init__(self):
        self.data_processor  = DataProcessor()
        self.model_trainer   = ModelTrainer()
        self.neural_network  = PhishingNeuralNetwork()
        self.threat_db       = ThreatDatabase()
        self.monitoring_agent  = MonitoringAgent()
        self.detection_agent   = None
        self.prevention_agent  = PreventionAgent()
        self.learning_agent    = LearningAgent(self.model_trainer, self.data_processor)
        self.email_agent       = EmailAgent()
        logger.info("PhishingDetectionSystem initialized")

    def train_models(self):
        _header("PHASE 1: DATA PREPARATION")
        df = self.data_processor.generate_synthetic_dataset()
        X_train, X_test, y_train, y_test = self.data_processor.prepare_data(df)

        _header("PHASE 2: ML MODEL TRAINING + CROSS VALIDATION")
        self.model_trainer.train_all_models(X_train, y_train)
        self.model_trainer.evaluate_models(X_test, y_test)

        print("\n" + "=" * 100)
        print("📊  MODEL COMPARISON  (includes Cross-Validation F1)")
        print("=" * 100)
        print(self.model_trainer.get_results_dataframe().to_string(index=False))
        print("=" * 100)

        # 🔥 Feature Importance
        fi = self.model_trainer.get_feature_importance(self.data_processor.feature_names)
        if not fi.empty:
            print("\n📊  FEATURE IMPORTANCE (Random Forest — Top 10)")
            print("-" * 40)
            print(fi.head(10).to_string(index=False))
        print()

        self.model_trainer.save_models()

        _header("PHASE 3: NEURAL NETWORK TRAINING")
        self.neural_network.build_model(input_dim=X_train.shape[1])
        self.neural_network.train(X_train, y_train, X_test, y_test)
        nn_r = self.neural_network.evaluate(X_test, y_test)
        print("\n📊  NEURAL NETWORK RESULTS")
        print("-" * 40)
        for k in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']:
            print(f"  {k.title():12s}: {nn_r[k]:.4f}")
        print()

        self.neural_network.save_model()
        joblib.dump(self.data_processor.get_scaler(), MODEL_DIR / "scaler.pkl")
        return X_train, X_test, y_train, y_test

    def simulate_real_time_detection(self, X_test, y_test):
        _header("PHASE 4: REAL-TIME URL DETECTION SIMULATION")
        self.detection_agent = DetectionAgent(
            ml_model=self.model_trainer.best_model,
            nn_model=self.neural_network,
            scaler=self.data_processor.get_scaler()
        )
        self.email_agent.detection_agent = self.detection_agent

        test_urls = [
            ("http://malicious-verify-account.xyz/login?id=12345",             "Phishing"),
            ("http://amaz0n-secure-verify.com/account/verify",                 "Phishing"),
            ("https://paypal.ru/confirm-payment",                              "Phishing"),
            ("http://192.168.1.1/login?redirect=bank",                         "Phishing"),
            ("http://bit.ly/secure-update-now",                                "Phishing"),
            ("https://www.google.com",                                         "Legitimate"),
            ("https://www.github.com",                                         "Legitimate"),
            ("https://www.amazon.com/orders",                                  "Legitimate"),
            ("https://stackoverflow.com/questions",                            "Legitimate"),
            ("https://www.microsoft.com/en-us/security",                       "Legitimate"),
        ]

        print(f"\n{'URL':<55} {'Expected':<12} {'Predicted':<12} {'Confidence':<12} {'Action'}")
        print("-" * 110)

        correct = 0
        for url, expected in test_urls:
            self.monitoring_agent.observe(url)
            self.monitoring_agent.act()
            self.detection_agent.observe(url)
            dr = self.detection_agent.act()
            self.prevention_agent.observe(dr)
            pr = self.prevention_agent.act()

            match = "✅" if dr['classification'] == expected else "❌"
            if dr['classification'] == expected:
                correct += 1

            display_url = url[:52] + "..." if len(url) > 55 else url
            print(f"{display_url:<55} {expected:<12} {dr['classification']:<12} "
                  f"{dr['confidence']:<12.2%} {pr['status'].upper()} {match}")

        print(f"\n  Simulation Accuracy: {correct}/{len(test_urls)} = {correct/len(test_urls):.0%}\n")

    def simulate_email_scanning(self):
        _header("PHASE 5: EMAIL PHISHING DETECTION")
        emails = [
            "Subject: Verify Your Account\nDear User,\nPlease verify immediately:\nhttp://secure-verify-account.xyz/login?id=abc123\nClick: http://verify-now-bank.net/confirm",
            "Subject: GitHub Security Alert\nCheck your account:\nhttps://github.com/security/alerts\nhttps://github.com/login",
            "Subject: Amazon Order\nhttps://www.amazon.com/orders\nhttps://amazon-secure-checkout.biz/confirm-payment",
        ]
        for idx, email in enumerate(emails, 1):
            self.email_agent.observe(email)
            result = self.email_agent.act()
            print(f"[Email {idx}] URLs found: {result['urls_found']}")
            for ur in result['url_results']:
                icon = "🚨" if ur['classification'] == "Phishing" else "✅"
                print(f"  {icon} {ur['url'][:60]:<62} {ur['classification']} ({ur['confidence']:.2%})")
            print()

    def display_statistics(self):
        _header("SYSTEM STATISTICS")
        stats = [
            ("Monitoring Agent",  self.monitoring_agent.get_monitoring_stats()),
            ("Detection Agent",   self.detection_agent.get_detection_stats() if self.detection_agent else {}),
            ("Prevention Agent",  self.prevention_agent.get_prevention_stats()),
            ("Learning Agent",    self.learning_agent.get_learning_stats()),
            ("Email Agent",       self.email_agent.get_email_stats()),
        ]
        for label, s in stats:
            print(f"  {label}:")
            for k, v in s.items():
                print(f"    {k:<25}: {v}")
            print()
        ts = self.threat_db.get_statistics()
        print(f"  Threat Database:")
        print(f"    {'Total Phishing':<25}: {ts.get('total_phishing', 0)}")
        print(f"    {'Total Legitimate':<25}: {ts.get('total_legitimate', 0)}")
        print(f"    {'Unique Domains':<25}: {len(ts.get('unique_domains', []))}")
        print()

    def run(self):
        try:
            logger.info("Starting Phishing Detection System...")
            X_train, X_test, y_train, y_test = self.train_models()
            self.simulate_real_time_detection(X_test, y_test)
            self.simulate_email_scanning()
            self.display_statistics()
            logger.info("System execution complete!")
        except Exception as e:
            logger.error(f"System error: {e}", exc_info=True)
            sys.exit(1)


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS + MAIN
# ══════════════════════════════════════════════════════════════════════════════

def _header(title: str):
    logger.info("=" * 80)
    logger.info(title)
    logger.info("=" * 80)
    print("\n" + "═" * 80)
    print(f"  {title}")
    print("═" * 80)


def main():
    print("\n╔" + "═" * 78 + "╗")
    print("║" + "REAL-TIME AI/ML PHISHING DETECTION AND PREVENTION SYSTEM".center(78) + "║")
    print("║" + "🔥 17 Features  |  📊 Cross-Validation  |  🌐 Flask API Ready".center(78) + "║")
    print("╚" + "═" * 78 + "╝\n")
    system = PhishingDetectionSystem()
    system.run()


if __name__ == "__main__":
    main()
