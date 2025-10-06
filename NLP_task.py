import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import zipfile
import os
import requests
import re
import spacy
from nltk.tokenize import word_tokenize
import nltk
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import LabelEncoder
import numpy as np
import joblib
from flask import Flask, request, jsonify
import warnings
warnings.filterwarnings('ignore')

# Download NLTK data
nltk.download('punkt')
nltk.download('stopwords')

# Step 1: Download the dataset (if not already downloaded)
url = "https://cs.stanford.edu/people/alecmgo/trainingandtestdata.zip"
zip_path = "trainingandtestdata.zip"

if not os.path.exists(zip_path):
    print("Downloading dataset...")
    r = requests.get(url)
    with open(zip_path, "wb") as f:
        f.write(r.content)

# Step 2: Unzip the file
with zipfile.ZipFile(zip_path, "r") as zip_ref:
    zip_ref.extractall(".")

# Step 3: Load training data
file_path = "training.1600000.processed.noemoticon.csv"

df = pd.read_csv(file_path, encoding="latin-1", header=None)
df.columns = ["target", "id", "date", "flag", "user", "text"]

# Map sentiment labels: 0 = negative, 4 = positive
df["target"] = df["target"].map({0: "negative", 4: "positive"})

# Optional: sample a smaller dataset for quicker experiments
df = df.sample(20000, random_state=42).reset_index(drop=True)

# Preview the data
print("Dataset shape:", df.shape)
print(df.head())

# Load training set
train_path = "training.1600000.processed.noemoticon.csv"
train_df = pd.read_csv(train_path, encoding="latin-1", header=None)
train_df.columns = ["target", "id", "date", "flag", "user", "text"]
train_df["target"] = train_df["target"].map({0: "negative", 4: "positive"})
train_df = train_df.sample(20000, random_state=42).reset_index(drop=True)  # Sample for speed

print("Training set:", train_df.shape)
print(train_df.head())

# Load manual test set
test_path = "testdata.manual.2009.06.14.csv"
test_df = pd.read_csv(test_path, encoding="latin-1", header=None)
test_df.columns = ["target", "id", "date", "flag", "user", "text"]

# This test set has labels 0 (negative), 2 (neutral), 4 (positive)
test_df["target"] = test_df["target"].map({0: "negative", 2: "neutral", 4: "positive"})

print("Test set:", test_df.shape)
print(test_df.head())

# Data visualization
print("Target value counts:")
print(df["target"].value_counts())

plt.figure(figsize=(10,6))
sns.countplot(x=df["target"].values)
plt.title("Sentiment Distribution")
plt.show()

# Tweet length analysis
tweet_lengths = df['text'].str.len()
plt.figure(figsize=(10, 6))
plt.hist(tweet_lengths, bins=50, color='skyblue', edgecolor='black')
plt.title('Distribution of Tweet Lengths')
plt.xlabel('Tweet Length (characters)')
plt.ylabel('Frequency')
plt.show()

print("Sample tweets:")
print(df["text"].head())

# Text cleaning function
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

print("Applying text cleaning...")
train_df["cleaned_text"] = train_df["text"].apply(clean_tweet).str.lower()
test_df["cleaned_text"] = test_df["text"].apply(clean_tweet).str.lower()


print("\n" + "=" * 60)
print("8) MODELING WITH SKLEARN PIPELINES")
print("=" * 60)


X_train = train_df["cleaned_text"]
y_train = train_df["target"]


test_binary_mask = test_df["target"].isin(["negative", "positive"])
X_test = test_df[test_binary_mask]["cleaned_text"]
y_test = test_df[test_binary_mask]["target"]


label_encoder = LabelEncoder()
y_train_encoded = label_encoder.fit_transform(y_train)
y_test_encoded = label_encoder.transform(y_test)

print(f"Label mapping: {dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)))}")

# Define pipelines
pipelines = {
    'NB_TFIDF': Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000, stop_words='english', ngram_range=(1, 2))),
        ('clf', MultinomialNB())
    ]),
    'NB_BOW': Pipeline([
        ('bow', CountVectorizer(max_features=5000, stop_words='english')),
        ('clf', MultinomialNB())
    ]),
    'LR_TFIDF': Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000, stop_words='english', ngram_range=(1, 2))),
        ('clf', LogisticRegression(random_state=42, max_iter=1000))
    ]),
    'LR_BOW': Pipeline([
        ('bow', CountVectorizer(max_features=5000, stop_words='english')),
        ('clf', LogisticRegression(random_state=42, max_iter=1000))
    ]),
    'SVM_TFIDF': Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000, stop_words='english', ngram_range=(1, 2))),
        ('clf', LinearSVC(random_state=42, max_iter=1000))
    ]),
    'SVM_BOW': Pipeline([
        ('bow', CountVectorizer(max_features=5000, stop_words='english')),
        ('clf', LinearSVC(random_state=42, max_iter=1000))
    ])
}

pipeline_results = []

print("Training pipelines...")
for name, pipeline in pipelines.items():
    print(f"  Training {name}...")
    
    
    pipeline.fit(X_train, y_train_encoded)
    
    
    y_pred = pipeline.predict(X_test)
    
   
    accuracy = accuracy_score(y_test_encoded, y_pred)
    f1 = f1_score(y_test_encoded, y_pred, average='weighted')
    precision = precision_score(y_test_encoded, y_pred, average='weighted')
    recall = recall_score(y_test_encoded, y_pred, average='weighted')
    
    pipeline_results.append({
        'Pipeline': name,
        'Accuracy': accuracy,
        'F1-Score': f1,
        'Precision': precision,
        'Recall': recall
    })


pipeline_df = pd.DataFrame(pipeline_results)
pipeline_df = pipeline_df.sort_values('Accuracy', ascending=False)

print("\n" + "=" * 60)
print("PIPELINE COMPARISON TABLE")
print("=" * 60)
print(pipeline_df.round(4))

# Find best pipeline
best_pipeline_name = pipeline_df.iloc[0]['Pipeline']
best_pipeline = pipelines[best_pipeline_name]
best_accuracy = pipeline_df.iloc[0]['Accuracy']

print(f"\n🏆 Best Pipeline: {best_pipeline_name} (Accuracy: {best_accuracy:.4f})")


print("\n" + "=" * 60)
print("9) DETAILED EVALUATION & ERROR ANALYSIS")
print("=" * 60)


y_pred_best = best_pipeline.predict(X_test)

print("Classification Report for Best Pipeline:")
print(classification_report(y_test_encoded, y_pred_best, 
                          target_names=label_encoder.classes_))


cm = confusion_matrix(y_test_encoded, y_pred_best)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_)
plt.title(f'Confusion Matrix - {best_pipeline_name}')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.show()


print("\nERROR ANALYSIS - MISCLASSIFIED EXAMPLES")
print("=" * 50)


misclassified_idx = []
y_pred_all = best_pipeline.predict(X_test)
for i, (true, pred) in enumerate(zip(y_test_encoded, y_pred_all)):
    if true != pred:
        misclassified_idx.append(i)


print(f"Showing {min(10, len(misclassified_idx))} misclassified tweets:")
print("-" * 60)

for i, idx in enumerate(misclassified_idx[:10]):
    original_text = test_df[test_binary_mask].iloc[idx]["text"]
    cleaned_text = X_test.iloc[idx]
    true_label = label_encoder.inverse_transform([y_test_encoded[idx]])[0]
    pred_label = label_encoder.inverse_transform([y_pred_all[idx]])[0]
    
    print(f"\n{i+1}. TRUE: {true_label.upper()}, PREDICTED: {pred_label.upper()}")
    print(f"   Original: '{original_text}'")
    print(f"   Cleaned:  '{cleaned_text}'")
    
   
    if true_label == 'positive' and pred_label == 'negative':
        print("   💡 Possible reason: Sarcasm, complex positive expression, or mixed sentiment")
    elif true_label == 'negative' and pred_label == 'positive':
        print("   💡 Possible reason: Mild negativity, ambiguous language, or ironic praise")
    else:
        print("   💡 Possible reason: Context-dependent or nuanced sentiment")


print("\n" + "=" * 60)
print("10) SAVING MODEL PIPELINE")
print("=" * 60)


class CompletePipeline:
    def __init__(self, text_pipeline, label_encoder):
        self.text_pipeline = text_pipeline
        self.label_encoder = label_encoder
    
    def predict(self, texts):
        
        if isinstance(texts, str):
            texts = [texts]
        
        
        cleaned_texts = [clean_tweet(text).lower() for text in texts]
        
        
        numerical_pred = self.text_pipeline.predict(cleaned_texts)
        
        
        return self.label_encoder.inverse_transform(numerical_pred)
    
    def predict_proba(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        
        cleaned_texts = [clean_tweet(text).lower() for text in texts]
        
        if hasattr(self.text_pipeline, 'predict_proba'):
            return self.text_pipeline.predict_proba(cleaned_texts)
        else:
            
            decision_func = self.text_pipeline.decision_function(cleaned_texts)
           
            proba = 1 / (1 + np.exp(-decision_func))
            return np.column_stack([1-proba, proba])


complete_pipeline = CompletePipeline(best_pipeline, label_encoder)


model_filename = 'sentiment_model.pkl'
joblib.dump(complete_pipeline, model_filename)
print(f"✅ Model saved as: {model_filename}")


loaded_pipeline = joblib.load(model_filename)
test_prediction = loaded_pipeline.predict(["I love this product!"])[0]
print(f"✅ Model loading test: 'I love this product!' → {test_prediction}")

print("\n" + "=" * 60)
print("11) BUILDING FLASK API")
print("=" * 60)

# Create app.py content
app_code = '''
from flask import Flask, request, jsonify
import joblib
import numpy as np
import re

app = Flask(__name__)

# Text cleaning function (same as training)
def clean_tweet(tweet):
    """
    Clean tweet by removing/replacing various elements
    """
    if isinstance(tweet, str):
        # Remove URLs
        tweet = re.sub(r'http\\S+|www\\S+|https\\S+', '', tweet, flags=re.MULTILINE)
        # Remove user mentions
        tweet = re.sub(r'@\\w+', '', tweet)
        # Remove hashtags (but keep the text)
        tweet = re.sub(r'#(\\w+)', r'\\1', tweet)
        # Remove emojis
        tweet = re.sub(r'[^\\x00-\\x7F]+', '', tweet)
        # Remove punctuation and replace numbers
        tweet = re.sub(r'[^\\w\\s]', ' ', tweet)
        tweet = re.sub(r'\\d+', '<NUM>', tweet)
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
    app.run(debug=True, host='0.0.0.0', port=5000)
'''

# Save the Flask app
with open('app.py', 'w', encoding='utf-8') as f:
    f.write(app_code)

print("✅ Flask API created: app.py")

# Create test script
test_api_code = '''
# test_api.py
import requests
import json

# Test the API
def test_api():
    base_url = "http://localhost:5000"
    
    print("Testing Sentiment Analysis API")
    print("=" * 50)
    
    # Test health endpoint
    try:
        health_response = requests.get(f"{base_url}/health")
        print(f"Health check: {health_response.json()}")
    except Exception as e:
        print(f"❌ Cannot connect to API: {e}")
        return
    
    # Test single prediction
    test_tweets = [
        "I love this product! It's amazing!",
        "This is the worst service ever.",
        "The movie was okay, nothing special.",
        "Great customer service and fast delivery!",
        "Terrible experience, would not recommend."
    ]
    
    print("\\nSingle Predictions:")
    print("-" * 30)
    
    for tweet in test_tweets:
        data = {"tweet": tweet}
        try:
            response = requests.post(f"{base_url}/predict", json=data)
            if response.status_code == 200:
                result = response.json()
                print(f"✅ '{tweet}' → {result['sentiment']} (confidence: {result['confidence']})")
            else:
                print(f"❌ Error for '{tweet}': {response.status_code} - {response.text}")
        except Exception as e:
            print(f"❌ Request failed for '{tweet}': {e}")
    
    # Test batch prediction
    print("\\nBatch Prediction:")
    print("-" * 30)
    
    batch_data = {"tweets": test_tweets}
    try:
        batch_response = requests.post(f"{base_url}/batch_predict", json=batch_data)
        if batch_response.status_code == 200:
            batch_result = batch_response.json()
            print(f"✅ Batch processed {batch_result['count']} tweets")
            for pred in batch_result['predictions'][:3]:  # Show first 3
                print(f"   '{pred['tweet']}' → {pred['sentiment']}")
        else:
            print(f"❌ Batch error: {batch_response.status_code} - {batch_response.text}")
    except Exception as e:
        print(f"❌ Batch request failed: {e}")

if __name__ == '__main__':
    test_api()
'''

with open('test_api.py', 'w', encoding='utf-8') as f:
    f.write(test_api_code)

print("✅ Test script created: test_api.py")