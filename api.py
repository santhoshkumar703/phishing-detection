"""
🌐 Flask API for Phishing Detection System
Run: python api.py
Endpoints:
  POST /predict          - Single URL prediction
  POST /predict/batch    - Multiple URLs
  POST /scan/email       - Email content scan
  GET  /stats            - System statistics
  GET  /health           - Health check
  GET  /blocked-urls     - All blocked URLs
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, request, jsonify
import numpy as np
import joblib
from pathlib import Path
from datetime import datetime

from config import API_CONFIG, MODEL_DIR
from logger import setup_logger
from main import (
    FeatureExtractor, ThreatDatabase,
    MonitoringAgent, DetectionAgent, PreventionAgent,
    LearningAgent, EmailAgent
)

logger = setup_logger(__name__)

app = Flask(__name__)

# ── Global instances ──────────────────────────────────────────────────────────
monitoring_agent  = MonitoringAgent()
prevention_agent  = PreventionAgent()
learning_agent    = LearningAgent()
email_agent       = EmailAgent()
detection_agent   = None
threat_db         = ThreatDatabase()


def load_models():
    """Load saved ML models and scaler"""
    global detection_agent

    ml_model, scaler = None, None

    # Try Ensemble first, fallback to Random Forest
    for model_name in ["ensemble_rf_gb_svm_.pkl", "random_forest.pkl"]:
        model_path = MODEL_DIR / model_name
        if model_path.exists():
            ml_model = joblib.load(model_path)
            logger.info(f"Loaded ML model: {model_name}")
            break

    scaler_path = MODEL_DIR / "scaler.pkl"
    if scaler_path.exists():
        scaler = joblib.load(scaler_path)
        logger.info("Loaded scaler")

    # Try Neural Network
    nn_model = None
    try:
        from main import PhishingNeuralNetwork
        nn = PhishingNeuralNetwork()
        nn.load_model()
        if nn.model:
            nn_model = nn
            logger.info("Loaded Neural Network")
    except Exception as e:
        logger.warning(f"NN not loaded: {e}")

    detection_agent = DetectionAgent(
        ml_model=ml_model, nn_model=nn_model, scaler=scaler
    )
    email_agent.detection_agent = detection_agent
    logger.info("Detection agent ready")


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint"""
    return jsonify({
        "status":    "healthy",
        "timestamp": datetime.now().isoformat(),
        "models_loaded": detection_agent is not None,
        "version":   "2.0 — 17 features"
    }), 200


@app.route("/predict", methods=["POST"])
def predict():
    """
    Single URL prediction
    Body: { "url": "https://example.com" }
    """
    data = request.get_json()
    if not data or "url" not in data:
        return jsonify({"error": "Missing 'url' in request body"}), 400

    url = data["url"].strip()
    if not url:
        return jsonify({"error": "URL cannot be empty"}), 400

    if detection_agent is None:
        return jsonify({"error": "Models not loaded. Run main.py first to train."}), 503

    try:
        # Extract features
        features = FeatureExtractor.extract_features(url)
        if features is None:
            return jsonify({"error": "Could not extract features from URL"}), 422

        # Detect
        monitoring_agent.observe(url)
        monitoring_agent.act()
        detection_agent.observe(url)
        detection_result = detection_agent.act()

        prevention_agent.observe(detection_result)
        prevention_result = prevention_agent.act()

        response = {
            "url":            url,
            "classification": detection_result["classification"],
            "confidence":     round(detection_result["confidence"], 4),
            "action":         prevention_result["status"].upper(),
            "threat_level":   _threat_level(detection_result["confidence"],
                                             detection_result["classification"]),
            "features":       {k: round(v, 4) if isinstance(v, float) else v
                               for k, v in features.items()},
            "timestamp":      datetime.now().isoformat(),
        }
        if prevention_result["status"] == "blocked":
            response["warning"] = prevention_result.get("warning", "")

        logger.info(f"Predicted: {url} → {detection_result['classification']}")
        return jsonify(response), 200

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/predict/batch", methods=["POST"])
def predict_batch():
    """
    Multiple URL predictions
    Body: { "urls": ["url1", "url2", ...] }
    """
    data = request.get_json()
    if not data or "urls" not in data:
        return jsonify({"error": "Missing 'urls' list in request body"}), 400

    urls = data["urls"]
    if not isinstance(urls, list) or len(urls) == 0:
        return jsonify({"error": "urls must be a non-empty list"}), 400

    if len(urls) > 100:
        return jsonify({"error": "Max 100 URLs per batch"}), 400

    if detection_agent is None:
        return jsonify({"error": "Models not loaded. Run main.py first."}), 503

    results = []
    phishing_count = 0

    for url in urls:
        try:
            detection_agent.observe(url)
            dr = detection_agent.act()
            prevention_agent.observe(dr)
            pr = prevention_agent.act()

            if dr["classification"] == "Phishing":
                phishing_count += 1

            results.append({
                "url":            url,
                "classification": dr["classification"],
                "confidence":     round(dr["confidence"], 4),
                "action":         pr["status"].upper(),
            })
        except Exception as e:
            results.append({"url": url, "error": str(e)})

    return jsonify({
        "total":           len(urls),
        "phishing_found":  phishing_count,
        "legitimate_found": len(urls) - phishing_count,
        "results":         results,
        "timestamp":       datetime.now().isoformat(),
    }), 200


@app.route("/scan/email", methods=["POST"])
def scan_email():
    """
    Scan email content for phishing URLs
    Body: { "content": "email body text..." }
    """
    data = request.get_json()
    if not data or "content" not in data:
        return jsonify({"error": "Missing 'content' in request body"}), 400

    content = data["content"]
    if not content.strip():
        return jsonify({"error": "Email content cannot be empty"}), 400

    if detection_agent is None:
        return jsonify({"error": "Models not loaded. Run main.py first."}), 503

    try:
        email_agent.observe(content)
        result = email_agent.act()

        phishing_urls = [r for r in result["url_results"] if r["classification"] == "Phishing"]
        verdict = "SUSPICIOUS" if phishing_urls else "CLEAN"

        return jsonify({
            "verdict":       verdict,
            "urls_found":    result["urls_found"],
            "phishing_urls": len(phishing_urls),
            "url_results":   result["url_results"],
            "timestamp":     datetime.now().isoformat(),
        }), 200

    except Exception as e:
        logger.error(f"Email scan error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/stats", methods=["GET"])
def stats():
    """System statistics"""
    threat_stats = threat_db.get_statistics()
    return jsonify({
        "monitoring":  monitoring_agent.get_monitoring_stats(),
        "detection":   detection_agent.get_detection_stats() if detection_agent else {},
        "prevention":  prevention_agent.get_prevention_stats(),
        "learning":    learning_agent.get_learning_stats(),
        "email":       email_agent.get_email_stats(),
        "threats": {
            "total_phishing":   threat_stats.get("total_phishing", 0),
            "total_legitimate": threat_stats.get("total_legitimate", 0),
            "unique_domains":   len(threat_stats.get("unique_domains", [])),
        },
        "timestamp": datetime.now().isoformat(),
    }), 200


@app.route("/blocked-urls", methods=["GET"])
def blocked_urls():
    """Get all blocked URLs"""
    urls = prevention_agent.get_blocked_urls()
    return jsonify({
        "count":        len(urls),
        "blocked_urls": urls,
    }), 200


@app.route("/recent-threats", methods=["GET"])
def recent_threats():
    """Get recent threats from database"""
    limit = request.args.get("limit", 10, type=int)
    return jsonify({
        "threats": threat_db.get_recent_threats(limit=limit),
    }), 200


# ── Error handlers ────────────────────────────────────────────────────────────

@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Endpoint not found", "available": [
        "GET  /health",
        "POST /predict",
        "POST /predict/batch",
        "POST /scan/email",
        "GET  /stats",
        "GET  /blocked-urls",
        "GET  /recent-threats",
    ]}), 404


@app.errorhandler(405)
def method_not_allowed(e):
    return jsonify({"error": "Method not allowed"}), 405


# ── Helper ────────────────────────────────────────────────────────────────────

def _threat_level(confidence: float, classification: str) -> str:
    if classification != "Phishing":
        return "NONE"
    if confidence > 0.85:
        return "HIGH"
    if confidence > 0.65:
        return "MEDIUM"
    return "LOW"


# ── Run ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n╔" + "═" * 60 + "╗")
    print("║" + "🌐  Phishing Detection API  v2.0".center(60) + "║")
    print("╚" + "═" * 60 + "╝\n")
    print("  ⚡ NOTE: Run main.py first to train and save models!\n")

    logger.info("Loading models...")
    load_models()

    logger.info(f"Starting Flask on {API_CONFIG['host']}:{API_CONFIG['port']}")
    app.run(
        host=API_CONFIG["host"],
        port=API_CONFIG["port"],
        debug=API_CONFIG["debug"]
    )
