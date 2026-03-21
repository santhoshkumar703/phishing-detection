import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gradio as gr
from main import FeatureExtractor, DataProcessor, ModelTrainer
from main import MonitoringAgent, DetectionAgent, PreventionAgent
import numpy as np

# Train models on startup
print("Training models...")
dp = DataProcessor()
mt = ModelTrainer()
X_train, X_test, y_train, y_test = dp.prepare_data()
mt.train_all_models(X_train, y_train)
mt.evaluate_models(X_test, y_test)

detection_agent  = DetectionAgent(ml_model=mt.best_model, scaler=dp.get_scaler())
prevention_agent = PreventionAgent()

def predict_url(url):
    """Check if URL is phishing or legitimate"""
    if not url.strip():
        return "⚠️ URL enter pannunga!", "", ""

    detection_agent.observe(url)
    result = detection_agent.act()

    if result is None:
        return "❌ Error — Valid URL enter pannunga!", "", ""

    prevention_agent.observe(result)
    pr = prevention_agent.act()

    classification = result['classification']
    confidence     = result['confidence']
    action         = pr['status'].upper()

    if classification == "Phishing":
        verdict = f"🚨 PHISHING DETECTED!"
        details = f"Confidence: {confidence:.2%}\nAction: {action}\n⛔ This URL is DANGEROUS!"
    else:
        verdict = f"✅ LEGITIMATE URL"
        details = f"Confidence: {confidence:.2%}\nAction: {action}\n✅ This URL is SAFE!"

    features_text = "\n".join([
        f"{k}: {v}" for k, v in result['features'].items()
    ])

    return verdict, details, features_text


# Gradio UI
with gr.Blocks(title="Phishing Detection System") as demo:
    gr.Markdown("""
    # 🛡️ AI Phishing Detection System
    ### URL-a enter pannu — Phishing-aa Legitimate-aa check pannurom!
    """)

    with gr.Row():
        url_input = gr.Textbox(
            label="🔗 Enter URL",
            placeholder="https://example.com",
            scale=4
        )
        check_btn = gr.Button("🔍 Check URL", variant="primary", scale=1)

    with gr.Row():
        verdict_out  = gr.Textbox(label="🎯 Verdict",  interactive=False)
        details_out  = gr.Textbox(label="📊 Details",  interactive=False)

    features_out = gr.Textbox(label="🔬 Extracted Features", interactive=False, lines=8)

    check_btn.click(
        fn=predict_url,
        inputs=url_input,
        outputs=[verdict_out, details_out, features_out]
    )

    gr.Markdown("""
    ### 🧪 Test URLs try pannunga:
    - Phishing: `http://secure-verify-account.xyz/login?id=123`
    - Legitimate: `https://www.google.com`
    """)

demo.launch()
