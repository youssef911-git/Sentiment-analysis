import flask
from flask import Flask, request, jsonify
import joblib
import numpy as np
import re
import sys
import os

app = Flask(__name__)

# Define the CompletePipeline class here (same as in training)
class CompletePipeline:
    def __init__(self, text_pipeline, label_encoder):
        self.text_pipeline = text_pipeline
        self.label_encoder = label_encoder
    
    def predict(self, texts):
        # Ensure input is list-like
        if isinstance(texts, str):
            texts = [texts]
        
        # Clean texts
        cleaned_texts = [clean_tweet(text).lower() for text in texts]
        
        # Predict
        numerical_pred = self.text_pipeline.predict(cleaned_texts)
        
        # Convert back to original labels
        return self.label_encoder.inverse_transform(numerical_pred)
    
    def predict_proba(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        
        cleaned_texts = [clean_tweet(text).lower() for text in texts]
        
        if hasattr(self.text_pipeline, 'predict_proba'):
            return self.text_pipeline.predict_proba(cleaned_texts)
        else:
            # For models like SVM that don't have predict_proba
            decision_func = self.text_pipeline.decision_function(cleaned_texts)
            # Convert to probability-like scores
            proba = 1 / (1 + np.exp(-decision_func))
            return np.column_stack([1-proba, proba])

# Text cleaning function (same as training)
def clean_tweet(tweet):
    """
    Clean tweet by removing/replacing various elements
    """
    if isinstance(tweet, str):
        # Remove URLs
        tweet = re.sub(r'http\S+|www\S+|https\S+', '', tweet, flags=re.MULTILINE)
        # Remove user mentions
        tweet = re.sub(r'@\w+', '', tweet)
        # Remove hashtags (but keep the text)
        tweet = re.sub(r'#(\w+)', r'\1', tweet)
        # Remove emojis
        tweet = re.sub(r'[^\x00-\x7F]+', '', tweet)
        # Remove punctuation and replace numbers
        tweet = re.sub(r'[^\w\s]', ' ', tweet)
        tweet = re.sub(r'\d+', '<NUM>', tweet)
        # Remove extra whitespace
        tweet = ' '.join(tweet.split())
    return tweet

# Load the model at startup
try:
    model = joblib.load('sentiment_model.pkl')
    print("✅ Sentiment model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None

@app.route('/')
def home():
    """Home page with API information"""
    return '''
    <h1>Sentiment Analysis API</h1>
    <p>Endpoints:</p>
    <ul>
        <li>POST /predict - Analyze sentiment of a single tweet</li>
        <li>POST /batch_predict - Analyze multiple tweets</li>
        <li>GET /health - Check API health</li>
    </ul>
    '''

@app.route('/predict', methods=['POST'])
def predict_sentiment():
    """Endpoint to predict sentiment of a tweet"""
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        # Get JSON data
        data = request.get_json()
        
        if not data or 'tweet' not in data:
            return jsonify({'error': 'No tweet provided'}), 400
        
        tweet = data['tweet']
        
        # Make prediction
        prediction = model.predict([tweet])[0]
        
        # Get confidence scores if available
        try:
            probabilities = model.predict_proba([tweet])[0]
            confidence = float(max(probabilities))
        except:
            confidence = 0.5  # Default confidence if not available
        
        response = {
            'tweet': tweet,
            'sentiment': prediction,
            'confidence': round(confidence, 4),
            'status': 'success'
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy', 
        'model_loaded': model is not None,
        'model_type': str(type(model).__name__) if model else None
    })

@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """Endpoint for batch predictions"""
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        data = request.get_json()
        
        if not data or 'tweets' not in data:
            return jsonify({'error': 'No tweets provided'}), 400
        
        tweets = data['tweets']
        
        if not isinstance(tweets, list):
            return jsonify({'error': 'Tweets must be a list'}), 400
        
        # Make predictions
        predictions = model.predict(tweets)
        
        # Get confidences if available
        try:
            all_probabilities = model.predict_proba(tweets)
            confidences = [float(max(probs)) for probs in all_probabilities]
        except:
            confidences = [0.5] * len(tweets)
        
        results = []
        for tweet, pred, conf in zip(tweets, predictions, confidences):
            results.append({
                'tweet': tweet,
                'sentiment': pred,
                'confidence': round(conf, 4)
            })
        
        return jsonify({
            'predictions': results,
            'count': len(results),
            'status': 'success'
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("Starting Sentiment Analysis API...")
    app.run(debug=True, host='0.0.0.0', port=5000)