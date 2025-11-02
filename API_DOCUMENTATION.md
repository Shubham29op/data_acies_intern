# 🚀 RAG Pipeline API Documentation

## Overview

The RAG Pipeline API provides RESTful endpoints for incident classification, knowledge article search, and intelligent incident resolution using Google Gemini LLM.

## Base URL

```
http://localhost:5000
```

## Authentication

Currently, no authentication is required. For production use, implement proper authentication.

## Endpoints

### 1. Health Check

**GET** `/health`

Check the health status of the API and its services.

**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2024-01-15T10:30:00.000Z",
  "services": {
    "rag_pipeline": true,
    "llm": true
  }
}
```

### 2. Classify Incident

**POST** `/classify`

Classify an incident into category and subcategory.

**Request Body:**
```json
{
  "incident_text": "User cannot access email and getting authentication error"
}
```

**Response:**
```json
{
  "incident_text": "User cannot access email and getting authentication error",
  "classification": {
    "category": "Software",
    "subcategory": "Email"
  },
  "timestamp": "2024-01-15T10:30:00.000Z"
}
```

### 3. Search Knowledge Articles

**POST** `/search`

Search for relevant knowledge articles based on incident description.

**Request Body:**
```json
{
  "incident_text": "User cannot access email",
  "category": "Software",  // Optional - will be auto-classified if not provided
  "top_k": 5               // Optional - default is 5
}
```

**Response:**
```json
{
  "incident_text": "User cannot access email",
  "category": "Software",
  "articles": [
    {
      "id": "doc_1",
      "metadata": {
        "title": "Email issue reported",
        "category": "Software",
        "summary": "The user reports a problem related to email",
        "resolution_steps": "1. Check network connection..."
      },
      "distance": 0.85
    }
  ],
  "count": 1,
  "timestamp": "2024-01-15T10:30:00.000Z"
}
```

### 4. Resolve Incident

**POST** `/resolve`

Complete incident resolution using the full RAG pipeline (classification + search + LLM generation).

**Request Body:**
```json
{
  "incident_text": "User cannot access email and getting authentication error",
  "top_k": 3,        // Optional - default is 5
  "use_llm": true    // Optional - default is true
}
```

**Response:**
```json
{
  "incident_text": "User cannot access email and getting authentication error",
  "classification": {
    "category": "Software",
    "subcategory": "Email"
  },
  "relevant_articles": [
    {
      "id": "doc_1",
      "metadata": {
        "title": "Email issue reported",
        "category": "Software",
        "summary": "The user reports a problem related to email",
        "resolution_steps": "1. Check network connection..."
      },
      "distance": 0.85
    }
  ],
  "resolution": "Subject: Re: User cannot access email and getting authentication error\n\nDear User,\n\nThank you for reporting the email access issue...",
  "response_method": "gemini_llm",
  "llm_available": true,
  "timestamp": "2024-01-15T10:30:00.000Z"
}
```

### 5. Get Articles Info

**GET** `/articles`

Get information about the knowledge base.

**Response:**
```json
{
  "total_articles": 50,
  "timestamp": "2024-01-15T10:30:00.000Z"
}
```

## Error Responses

All endpoints return error responses in the following format:

```json
{
  "error": "Error message description"
}
```

**Common HTTP Status Codes:**
- `200` - Success
- `400` - Bad Request (missing required fields)
- `404` - Endpoint not found
- `500` - Internal Server Error

## Usage Examples

### cURL Examples

#### Health Check
```bash
curl -X GET http://localhost:5000/health
```

#### Classify Incident
```bash
curl -X POST http://localhost:5000/classify \
  -H "Content-Type: application/json" \
  -d '{"incident_text": "Printer is not working"}'
```

#### Search Articles
```bash
curl -X POST http://localhost:5000/search \
  -H "Content-Type: application/json" \
  -d '{"incident_text": "Network connection is slow", "top_k": 3}'
```

#### Resolve Incident
```bash
curl -X POST http://localhost:5000/resolve \
  -H "Content-Type: application/json" \
  -d '{"incident_text": "Software application crashes", "use_llm": true}'
```

### Python Examples

#### Using requests library
```python
import requests

# Health check
response = requests.get("http://localhost:5000/health")
print(response.json())

# Classify incident
payload = {"incident_text": "User cannot access email"}
response = requests.post("http://localhost:5000/classify", json=payload)
print(response.json())

# Resolve incident
payload = {
    "incident_text": "Printer is not working",
    "top_k": 3,
    "use_llm": True
}
response = requests.post("http://localhost:5000/resolve", json=payload)
print(response.json())
```

#### Using JavaScript (Node.js)
```javascript
const axios = require('axios');

// Health check
const healthResponse = await axios.get('http://localhost:5000/health');
console.log(healthResponse.data);

// Resolve incident
const resolveResponse = await axios.post('http://localhost:5000/resolve', {
    incident_text: 'User cannot access email',
    top_k: 3,
    use_llm: true
});
console.log(resolveResponse.data);
```

## Integration Guidelines

### 1. Error Handling
Always check for error responses and handle them appropriately:
```python
response = requests.post(url, json=payload)
if response.status_code == 200:
    data = response.json()
    # Process successful response
else:
    error = response.json()
    print(f"Error: {error['error']}")
```

### 2. Rate Limiting
The API doesn't currently implement rate limiting, but consider implementing it for production use.

### 3. Timeout Handling
Set appropriate timeouts for API calls:
```python
response = requests.post(url, json=payload, timeout=30)
```

### 4. Retry Logic
Implement retry logic for failed requests:
```python
import time
from requests.exceptions import RequestException

def api_call_with_retry(url, payload, max_retries=3):
    for attempt in range(max_retries):
        try:
            response = requests.post(url, json=payload, timeout=30)
            return response
        except RequestException as e:
            if attempt == max_retries - 1:
                raise e
            time.sleep(2 ** attempt)  # Exponential backoff
```

## Testing

Use the provided test client to verify API functionality:

```bash
python test_api.py
```

## Deployment

### Environment Variables
- `GOOGLE_API_KEY` - Your Google Gemini API key
- `PORT` - Server port (default: 5000)

### Production Considerations
1. **Authentication**: Implement proper authentication
2. **Rate Limiting**: Add rate limiting to prevent abuse
3. **Logging**: Implement comprehensive logging
4. **Monitoring**: Add health checks and monitoring
5. **SSL**: Use HTTPS in production
6. **Load Balancing**: Consider load balancing for high traffic

## Support

For issues or questions, check the logs and refer to the main README.md file.
