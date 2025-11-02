#!/usr/bin/env python3
"""
Test Client for RAG Pipeline Flask API
"""

import requests
import json
import time

# API Configuration
BASE_URL = "http://localhost:5000"

def test_health():
    """Test the health check endpoint"""
    print("🔍 Testing Health Check...")
    try:
        response = requests.get(f"{BASE_URL}/health")
        if response.status_code == 200:
            data = response.json()
            print("✅ Health Check Passed")
            print(f"   Status: {data['status']}")
            print(f"   RAG Pipeline: {data['services']['rag_pipeline']}")
            print(f"   LLM: {data['services']['llm']}")
            return True
        else:
            print(f"❌ Health Check Failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Health Check Error: {e}")
        return False

def test_classify():
    """Test the classify endpoint"""
    print("\n🔍 Testing Classification...")
    
    test_incidents = [
        "User cannot access email and getting authentication error",
        "Printer is not working",
        "Network connection is slow",
        "Software application crashes"
    ]
    
    for incident in test_incidents:
        try:
            payload = {"incident_text": incident}
            response = requests.post(f"{BASE_URL}/classify", json=payload)
            
            if response.status_code == 200:
                data = response.json()
                print(f"✅ '{incident[:30]}...' → {data['classification']['category']} - {data['classification']['subcategory']}")
            else:
                print(f"❌ Classification failed for '{incident[:30]}...': {response.status_code}")
                
        except Exception as e:
            print(f"❌ Classification error for '{incident[:30]}...': {e}")

def test_search():
    """Test the search endpoint"""
    print("\n🔍 Testing Article Search...")
    
    try:
        payload = {
            "incident_text": "User cannot access email",
            "top_k": 3
        }
        response = requests.post(f"{BASE_URL}/search", json=payload)
        
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Found {data['count']} articles for email issue")
            for i, article in enumerate(data['articles'][:2], 1):
                title = article['metadata'].get('title', 'No Title')
                print(f"   {i}. {title}")
        else:
            print(f"❌ Search failed: {response.status_code}")
            
    except Exception as e:
        print(f"❌ Search error: {e}")

def test_resolve():
    """Test the full resolve endpoint"""
    print("\n🔍 Testing Full Resolution...")
    
    try:
        payload = {
            "incident_text": "User cannot access email and getting authentication error",
            "top_k": 3,
            "use_llm": True
        }
        response = requests.post(f"{BASE_URL}/resolve", json=payload)
        
        if response.status_code == 200:
            data = response.json()
            print("✅ Full Resolution Successful")
            print(f"   Classification: {data['classification']['category']} - {data['classification']['subcategory']}")
            print(f"   Articles Found: {len(data['relevant_articles'])}")
            print(f"   Response Method: {data['response_method']}")
            print(f"   LLM Available: {data['llm_available']}")
            
            # Show a snippet of the resolution
            resolution = data['resolution']
            print(f"   Resolution Preview: {resolution[:100]}...")
            
        else:
            print(f"❌ Resolution failed: {response.status_code}")
            print(f"   Error: {response.text}")
            
    except Exception as e:
        print(f"❌ Resolution error: {e}")

def test_articles_info():
    """Test the articles info endpoint"""
    print("\n🔍 Testing Articles Info...")
    
    try:
        response = requests.get(f"{BASE_URL}/articles")
        
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Knowledge Base: {data['total_articles']} articles")
        else:
            print(f"❌ Articles info failed: {response.status_code}")
            
    except Exception as e:
        print(f"❌ Articles info error: {e}")

def main():
    """Run all tests"""
    print("🚀 RAG Pipeline API Test Client")
    print("=" * 50)
    print()
    
    # Wait a moment for the server to be ready
    print("⏳ Waiting for server to be ready...")
    time.sleep(2)
    
    # Run tests
    if test_health():
        test_classify()
        test_search()
        test_resolve()
        test_articles_info()
    else:
        print("❌ Server is not responding. Make sure the Flask API is running.")
        print("   Run: python app.py")
    
    print("\n🎉 Test completed!")

if __name__ == "__main__":
    main()
