"""
ISY503 Assessment 3 – Flask Web Application
Author: Tayab Din Memon
Serves a web interface for sentiment analysis using the trained LSTM model.
"""

from flask import Flask, render_template, request, jsonify
import os

app = Flask(__name__)

# Load model once at startup
model_instance = None
vocab_instance  = None

def get_model():
    global model_instance, vocab_instance
    if model_instance is None:
        from model import load_model_for_inference
        model_instance, vocab_instance = load_model_for_inference()
    return model_instance, vocab_instance


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    text = data.get('text', '').strip()
    if not text:
        return jsonify({'error': 'No text provided'}), 400
    try:
        from model import predict_sentiment
        model, vocab = get_model()
        label, confidence = predict_sentiment(text, model, vocab)
        return jsonify({
            'label':      label,
            'confidence': confidence,
            'is_positive': label == 'Positive review'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
