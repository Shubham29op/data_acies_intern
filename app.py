#!/usr/bin/env python3
"""
Flask API for RAG Pipeline - Incident Resolution System
Enhanced with integrated summarization in resolve endpoint
"""

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from datetime import datetime
import logging
import os
import torch
from dotenv import load_dotenv

# Import our RAG pipeline components
from rag_pipeline import RAGPipeline
from llm_integration import GeminiLLM
from summarize_shubham import IncidentSummarizer

load_dotenv()

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# Global variables
rag_pipeline = None
llm = None
summarizer = None

def initialize_services():
    """Initialize RAG pipeline, LLM, and Summarizer services."""
    global rag_pipeline, llm, summarizer
    
    try:
        logger.info("Initializing RAG Pipeline...")
        rag_pipeline = RAGPipeline()
        logger.info("✅ RAG Pipeline initialized successfully")
        
        logger.info("Initializing Gemini LLM...")
        llm = GeminiLLM()
        logger.info("✅ Gemini LLM initialized successfully")
        
        logger.info("Initializing Incident Summarizer...")
        model_path = os.path.join(os.getcwd(), 'models', 'incident_summarizer')
        
        if os.path.exists(model_path):
            try:
                summarizer = IncidentSummarizer(model_path)
                logger.info("✅ Incident Summarizer initialized successfully")
            except Exception as e:
                logger.error(f"❌ Error initializing summarizer: {e}")
                summarizer = None
        else:
            cpu_model_path = "models/incident_summarizer_cpu"
            if os.path.exists(cpu_model_path):
                try:
                    summarizer = IncidentSummarizer(cpu_model_path)
                    logger.info(f"✅ Incident Summarizer initialized from fallback")
                except Exception as e:
                    logger.error(f"❌ Error with fallback: {e}")
                    summarizer = None
            else:
                logger.warning("⚠️ Summarizer model not found")
                summarizer = None
        
        return True
    except Exception as e:
        logger.error(f"❌ Critical error during initialization: {e}")
        return False

@app.route('/', methods=['GET'])
def index():
    """Serve the main HTML frontend."""
    return render_template('index.html')

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "services": {
            "rag_pipeline": rag_pipeline is not None,
            "llm": llm is not None,
            "summarizer": summarizer is not None
        }
    })

@app.route('/resolve', methods=['POST'])
def resolve_incident():
    """
    Enhanced resolve endpoint with integrated workflow:
    1. Summarize incident text
    2. Classify the summarized text
    3. Retrieve relevant articles
    4. Generate resolution using LLM
    """
    if not rag_pipeline:
        return jsonify({"error": "RAG Pipeline not initialized"}), 503
    
    try:
        data = request.get_json()
        if not data or 'incident_text' not in data:
            return jsonify({"error": "incident_text is required"}), 400
        
        incident_text = data['incident_text']
        top_k = data.get('top_k', 5)
        use_llm = data.get('use_llm', True) if llm else False
        
        # Step 1: Summarize the incident (if summarizer is available)
        summarized_text = incident_text
        summary_used = False
        
        if summarizer:
            try:
                logger.info("Summarizing incident text...")
                summarized_text = summarizer.summarize(incident_text)
                summary_used = True
                logger.info(f"✅ Summary generated: {summarized_text[:100]}...")
            except Exception as e:
                logger.warning(f"Summarization failed, using original text: {e}")
                summarized_text = incident_text
        else:
            logger.info("Summarizer not available, using original text")
        
        # Step 2: Classify the incident (using summarized text)
        logger.info("Classifying incident...")
        classification = rag_pipeline.classify_incident(summarized_text)
        logger.info(f"✅ Classification: {classification['category']} - {classification['subcategory']}")
        
        # Step 3: Retrieve relevant knowledge articles (using summarized text)
        logger.info("Retrieving relevant articles...")
        articles = rag_pipeline.retrieve_relevant_articles(
            summarized_text,
            classification['category'],
            top_k
        )
        logger.info(f"✅ Found {len(articles)} relevant articles")
        
        # Step 4: Generate resolution using LLM or fallback
        resolution = ""
        response_method = "fallback"
        
        if use_llm and articles and llm:
            try:
                logger.info("Generating resolution with LLM...")
                solution = llm.generate_response(
                    incident_description=summarized_text,
                    classification=classification,
                    relevant_articles=articles
                )
                resolution = solution.get('response', '')
                response_method = "gemini_llm"
                logger.info("✅ LLM resolution generated")
            except Exception as e:
                logger.warning(f"LLM generation failed, using fallback: {e}")
                resolution = _generate_fallback_response(incident_text, classification, articles)
        else:
            logger.info("Using fallback response generation")
            resolution = _generate_fallback_response(incident_text, classification, articles)

        return jsonify({
            "original_text": incident_text,
            "summarized_text": summarized_text,
            "summary_used": summary_used,
            "classification": classification,
            "relevant_articles": articles,
            "resolution": resolution,
            "response_method": response_method,
            "llm_available": llm is not None,
            "summarizer_available": summarizer is not None,
            "timestamp": datetime.now().isoformat()
        })
        
    except torch.cuda.OutOfMemoryError:
        logger.error("GPU out of memory")
        return jsonify({"error": "Server resource constraints. Please try again."}), 503
    except Exception as e:
        logger.error(f"Error in /resolve endpoint: {e}")
        return jsonify({"error": "An internal error occurred during resolution."}), 500

@app.route('/classify', methods=['POST'])
def classify_incident():
    """Classify an incident based on its description."""
    if not rag_pipeline:
        return jsonify({"error": "RAG Pipeline not initialized"}), 503
    
    try:
        data = request.get_json()
        if not data or 'incident_text' not in data:
            return jsonify({"error": "incident_text is required"}), 400
        
        incident_text = data['incident_text']
        classification = rag_pipeline.classify_incident(incident_text)
        
        return jsonify({
            "incident_text": incident_text,
            "classification": classification,
            "timestamp": datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Error in /classify endpoint: {e}")
        return jsonify({"error": "An internal error occurred during classification."}), 500

@app.route('/search', methods=['POST'])
def search_articles():
    """Search for relevant knowledge articles."""
    if not rag_pipeline:
        return jsonify({"error": "RAG Pipeline not initialized"}), 503
    
    try:
        data = request.get_json()
        if not data or 'incident_text' not in data:
            return jsonify({"error": "incident_text is required"}), 400
        
        incident_text = data['incident_text']
        category = data.get('category')
        top_k = data.get('top_k', 5)
        
        if not category:
            classification = rag_pipeline.classify_incident(incident_text)
            category = classification['category']
        
        articles = rag_pipeline.retrieve_relevant_articles(incident_text, category, top_k)
        
        return jsonify({
            "incident_text": incident_text,
            "category": category,
            "articles": articles,
            "count": len(articles),
            "timestamp": datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Error in /search endpoint: {e}")
        return jsonify({"error": "An internal error occurred during article search."}), 500

@app.route('/summarize', methods=['POST'])
def summarize_incident():
    """Summarize the provided incident text."""
    if not summarizer:
        return jsonify({'error': 'Summarizer service is not initialized'}), 503
        
    try:
        data = request.get_json()
        incident_text = data.get("incident_text") or data.get("text")
        
        if not incident_text or not incident_text.strip():
            return jsonify({'error': 'Missing or empty text/incident_text'}), 400
            
        summary = summarizer.summarize(incident_text)
        if not summary or not summary.strip():
            return jsonify({'error': 'Failed to generate summary'}), 500
            
        return jsonify({
            'original_text': incident_text,
            'summary': summary,
            'timestamp': datetime.now().isoformat()
        })
        
    except torch.cuda.OutOfMemoryError:
        logger.error("GPU out of memory")
        return jsonify({'error': 'Resource constraints'}), 503
    except Exception as e:
        logger.error(f"Error in /summarize: {e}")
        return jsonify({'error': 'Internal server error'}), 500

@app.route('/articles', methods=['GET'])
def get_articles_info():
    """Get knowledge base metadata."""
    if not rag_pipeline:
        return jsonify({"error": "RAG Pipeline not initialized"}), 503
    
    try:
        count = rag_pipeline.collection.count()
        return jsonify({
            "total_articles": count,
            "timestamp": datetime.now().isoformat()
        })
    except Exception as e:
        logger.error(f"Error getting articles info: {e}")
        return jsonify({"error": "Internal error"}), 500

def _generate_fallback_response(incident_text, classification, articles):
    """Generate structured fallback response."""
    if not articles:
        return f"Incident classified as {classification['category']} - {classification['subcategory']}. No relevant knowledge articles found. Please escalate to support."
    
    best_article = articles[0]
    summary = best_article['metadata'].get('summary', 'No summary available.')
    resolution_steps = best_article['metadata'].get('resolution_steps', 'No steps available.')
    
    return (
        f"Subject: Re: {incident_text}\n\n"
        "Dear User,\n\n"
        f"Your issue has been classified as {classification['category']} - {classification['subcategory']}.\n\n"
        "Based on our knowledge base:\n\n"
        f"**Summary:** {summary}\n\n"
        f"**Resolution Steps:** {resolution_steps}\n\n"
        "If this doesn't resolve your issue, please reply for assistance.\n\n"
        "Best regards,\nIT Support Team"
    )

@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint not found"}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error"}), 500

if __name__ == '__main__':
    if initialize_services():
        logger.info("🚀 Starting Flask API server...")
        logger.info("📋 Available endpoints:")
        logger.info("  GET  /           - Web frontend")
        logger.info("  GET  /health     - Health check")
        logger.info("  POST /classify   - Classify incident")
        logger.info("  POST /search     - Search articles")
        logger.info("  POST /resolve    - Full resolution (with summarization)")
        logger.info("  POST /summarize  - Summarize incident")
        logger.info("  GET  /articles   - Knowledge base info")
        
        port = int(os.environ.get('PORT', 5000))
        
        app.run(
            host='0.0.0.0',
            port=port,
            debug=False
        )
    else:
        logger.error("❌ Failed to initialize services. Server will not start.")
        exit(1)