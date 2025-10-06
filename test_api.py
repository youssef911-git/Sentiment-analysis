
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
    
    print("\nSingle Predictions:")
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
    print("\nBatch Prediction:")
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
