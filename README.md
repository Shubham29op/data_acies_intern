# 🚀 RAG Pipeline with Gemini LLM - Incident Resolution System

A complete Retrieval-Augmented Generation (RAG) pipeline that classifies IT incidents and provides intelligent solutions using Google Gemini LLM.

## 📋 Overview

This system combines:
- **Incident Classification**: Pre-trained ML models for categorizing IT incidents
- **Vector Database**: ChromaDB for storing and retrieving knowledge articles
- **LLM Integration**: Google Gemini for generating intelligent responses
- **RAG Pipeline**: Complete workflow from incident input to solution output

## 🏗️ Architecture

```
Incident Input → Classification → Knowledge Retrieval → LLM Generation → Solution Output
```

## 📁 Project Structure

```
RAG_Pipeline_Project/
├── README.md                    # This file
├── API_DOCUMENTATION.md         # Complete API documentation
├── requirements.txt             # Python dependencies
├── app.py                      # Flask API server with web interface
├── launch_web.py               # Web interface launcher
├── test_api.py                 # API test client
├── run.py                      # Simple launcher script
├── templates/                   # Web interface templates
│   └── index.html              # Main web interface
├── rag_pipeline.py             # Core RAG pipeline implementation
├── llm_integration.py          # Google Gemini LLM integration
├── final_resolver.py           # Command-line application
├── knowledge_articles.csv      # Knowledge base articles
├── category_model.pkl          # Pre-trained category classification model
├── subcategory_model.pkl       # Pre-trained subcategory classification model
├── category_label_encoder.pkl  # Category label encoder
├── subcategory_label_encoder.pkl # Subcategory label encoder
└── tfidf_vectorizer.pkl        # TF-IDF vectorizer for text processing
```

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Set Up Environment Variables
Create a `.env` file in the project directory:
```
GOOGLE_API_KEY=your_google_gemini_api_key_here
```

### 3. Run the Application

#### Option A: Web Interface (Recommended for Users)
```bash
# Launch the web interface (starts server + opens browser)
python launch_web.py
```

#### Option B: Flask API (Recommended for Integration)
```bash
# Start the API server
python app.py

# In another terminal, test the API
python test_api.py
```

#### Option C: Command Line Interface
```bash
python final_resolver.py "Your incident description here"
```

#### Option D: Simple Launcher
```bash
python run.py "Your incident description here"
```

## 💡 Usage Examples

### Web Interface Usage
```bash
# Launch the complete web interface
python launch_web.py

# This will:
# 1. Start the Flask server
# 2. Open your browser automatically
# 3. Show a beautiful web form for incidents
# 4. Display AI-generated solutions
```

### Flask API Usage
```bash
# Start the server
python app.py

# Test with curl
curl -X POST http://localhost:5000/resolve \
  -H "Content-Type: application/json" \
  -d '{"incident_text": "User cannot access email"}'

# Or use the test client
python test_api.py
```

### Command Line Usage
```bash
python final_resolver.py "User cannot access email and getting authentication error"
python final_resolver.py "Printer is not working"
python final_resolver.py "Network connection is slow"
python final_resolver.py "Software application crashes"
python final_resolver.py "Computer is running very slow"
```

## 🌐 Web Interface

A beautiful, modern web interface for easy incident resolution:

### Features
- **📝 Simple Form**: Easy incident description input
- **🔧 Configurable Options**: Choose number of articles and LLM usage
- **🤖 AI-Powered**: Gemini LLM generates intelligent solutions
- **📱 Responsive Design**: Works on desktop and mobile
- **🎨 Modern UI**: Beautiful gradient design with smooth animations
- **📊 Detailed Results**: Shows classification, articles, and AI solutions

### How to Use
1. Run `python launch_web.py`
2. Browser opens automatically
3. Enter incident description
4. Click "Resolve Incident"
5. View AI-generated solution

## 🔌 API Integration

The Flask API provides easy integration with other systems:

### Available Endpoints
- `GET /` - Web frontend
- `GET /health` - Health check
- `POST /classify` - Classify incidents
- `POST /search` - Search knowledge articles
- `POST /resolve` - Full incident resolution
- `GET /articles` - Knowledge base info

### Example API Response
```json
{
  "incident_text": "User cannot access email",
  "classification": {
    "category": "Software",
    "subcategory": "Email"
  },
  "relevant_articles": [...],
  "resolution": "Subject: Re: User cannot access email...",
  "response_method": "gemini_llm",
  "llm_available": true,
  "timestamp": "2024-01-15T10:30:00.000Z"
}
```

See `API_DOCUMENTATION.md` for complete API documentation.

## 🔧 How It Works

### 1. Incident Classification
- Uses pre-trained MultinomialNB models
- Classifies incidents into categories and subcategories
- Supports: Software, Hardware, Network, Access, Other

### 2. Knowledge Retrieval
- Stores knowledge articles in ChromaDB vector database
- Uses TF-IDF embeddings for fast similarity search
- Retrieves relevant articles based on incident description

### 3. LLM Generation
- Google Gemini LLM generates intelligent responses
- Combines incident context with knowledge articles
- Provides professional, actionable solutions

### 4. Fallback System
- If LLM fails, provides knowledge base solutions
- Ensures system reliability and availability

## 📊 Features

- ✅ **Smart Classification**: Automatic incident categorization
- ✅ **Intelligent Retrieval**: Semantic search of knowledge base
- ✅ **AI-Powered Solutions**: Gemini LLM generated responses
- ✅ **Fallback Support**: Reliable knowledge base responses
- ✅ **Professional Output**: Formatted, actionable solutions
- ✅ **Fast Processing**: Optimized for quick responses

## 🛠️ Technical Details

### Dependencies
- `flask`: Web framework (for future API)
- `chromadb`: Vector database
- `google-generativeai`: Gemini LLM integration
- `pandas`: Data processing
- `scikit-learn`: ML models and TF-IDF
- `numpy`: Numerical operations
- `joblib`: Model serialization
- `python-dotenv`: Environment variables
- `nltk`: Natural language processing
- `requests`: HTTP requests
- `flask-cors`: CORS support

### Models Used
- **Classification**: MultinomialNB with TF-IDF features
- **Embeddings**: TF-IDF (fast and effective)
- **LLM**: Google Gemini 1.5 Flash / 1.0 Pro

## 🎯 Output Format

The system provides:
1. **Incident Classification**: Category and subcategory
2. **Relevant Articles**: Top matching knowledge base entries
3. **Intelligent Solution**: LLM-generated comprehensive response
4. **Resolution Steps**: Actionable troubleshooting steps
5. **Escalation Info**: When and how to escalate

## 🔍 Example Output

```
🚀 Final Incident Resolver - Complete RAG Pipeline
============================================================
📦 Initializing RAG Pipeline...
✅ Pipeline initialized!
📚 Loading knowledge articles...
✅ Loaded 50 articles
✅ Using existing 20 articles in database

🔍 Processing incident: User cannot access email and getting authentication error
--------------------------------------------------
📋 Step 1: Classifying incident...
✅ Classification: Software - Email
🔍 Step 2: Searching knowledge articles...
✅ Found 3 relevant articles

📋 Relevant Knowledge Articles:
----------------------------------------
1. Email issue reported (Software)
   Summary: The user reports a problem related to email....

🤖 Step 3: Generating intelligent solution...

============================================================
📋 INTELLIGENT SOLUTION (Gemini LLM):
============================================================
Subject: Regarding your email access issue

Dear User,

Thank you for reporting the email access issue you are experiencing...

**Resolution Steps:**
1. Identify the component causing the issue
2. Perform a reset of the affected configuration or service
3. Confirm with the user that functionality is restored

**Workarounds:**
If you can access your email via a web browser (webmail), this provides a temporary workaround...

**Escalation:**
If you have completed the above steps and still cannot access your email...

============================================================
🎉 Incident resolution completed successfully!
============================================================
```

## 🚀 Future Enhancements

- [x] Web API with Flask ✅
- [x] User interface ✅
- [ ] Incident history tracking
- [ ] Performance analytics
- [ ] Multi-language support
- [ ] Integration with ticketing systems
- [ ] Authentication and rate limiting
- [ ] Docker containerization

## 📝 License

This project is for educational and demonstration purposes.

## 🤝 Support

For issues or questions, please refer to the code comments and documentation within each file.

---

**Built with ❤️ using Python, ChromaDB, and Google Gemini LLM**
