import pandas as pd
import chromadb
from chromadb.config import Settings
import joblib
import re
import nltk
from nltk.corpus import stopwords
import os
from typing import List, Dict, Tuple
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RAGPipeline:
    def __init__(self, vector_db_path: str = "./chroma_db"):
        """
        Initialize the RAG Pipeline with classification models and vector database
        
        Args:
            vector_db_path: Path to store the ChromaDB vector database
        """
        self.vector_db_path = vector_db_path
        self.chroma_client = None
        self.collection = None
        self.embedding_model = None
        
        # Load pre-trained models
        self.category_model = None
        self.subcategory_model = None
        self.tfidf_vectorizer = None
        self.category_label_encoder = None
        self.subcategory_label_encoder = None
        
        # Initialize components
        self._load_models()
        self._setup_vector_database()
        self._setup_embedding_model()
        
    def _load_models(self):
        """Load the pre-trained classification models and encoders"""
        try:
            self.category_model = joblib.load('category_model.pkl')
            self.subcategory_model = joblib.load('subcategory_model.pkl')
            self.tfidf_vectorizer = joblib.load('tfidf_vectorizer.pkl')
            self.category_label_encoder = joblib.load('category_label_encoder.pkl')
            self.subcategory_label_encoder = joblib.load('subcategory_label_encoder.pkl')
            logger.info("Successfully loaded all classification models")
        except Exception as e:
            logger.error(f"Error loading models: {e}")
            raise
    
    def _setup_vector_database(self):
        """Initialize ChromaDB client and collection"""
        try:
            self.chroma_client = chromadb.PersistentClient(path=self.vector_db_path)
            
            # Create or get collection
            try:
                self.collection = self.chroma_client.get_collection("knowledge_articles")
                logger.info("Connected to existing knowledge articles collection")
            except:
                self.collection = self.chroma_client.create_collection("knowledge_articles")
                logger.info("Created new knowledge articles collection")
                
        except Exception as e:
            logger.error(f"Error setting up vector database: {e}")
            raise
    
    def _setup_embedding_model(self):
        """Initialize the sentence transformer model for embeddings"""
        try:
            # Use TF-IDF for embeddings instead of SentenceTransformer for faster startup
            logger.info("Using TF-IDF for embeddings (faster startup)")
            self.embedding_model = None  # We'll use TF-IDF from the loaded vectorizer
        except Exception as e:
            logger.error(f"Error setting up embedding model: {e}")
            raise
    
    def _clean_text(self, text: str) -> str:
        """Clean and preprocess text data"""
        if not isinstance(text, str):
            return ""
        
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove stopwords
        try:
            stop_words = set(stopwords.words('english'))
            text = ' '.join([word for word in text.split() if word not in stop_words])
        except:
            # If NLTK stopwords are not available, just return cleaned text
            pass
            
        return text
    
    def classify_incident(self, incident_text: str) -> Dict[str, str]:
        """
        Classify an incident into category and subcategory
        
        Args:
            incident_text: The incident description
            
        Returns:
            Dictionary with predicted category and subcategory
        """
        try:
            # Clean the text
            cleaned_text = self._clean_text(incident_text)
            
            # Vectorize using TF-IDF
            transformed_text = self.tfidf_vectorizer.transform([cleaned_text])
            
            # Predict category and subcategory
            category_encoded = self.category_model.predict(transformed_text)[0]
            subcategory_encoded = self.subcategory_model.predict(transformed_text)[0]
            
            # Convert back to labels
            category = self.category_label_encoder.inverse_transform([category_encoded])[0]
            subcategory = self.subcategory_label_encoder.inverse_transform([subcategory_encoded])[0]
            
            return {
                "category": category,
                "subcategory": subcategory
            }
            
        except Exception as e:
            logger.error(f"Error classifying incident: {e}")
            return {"category": "Unknown", "subcategory": "Unknown"}
    
    def load_knowledge_articles(self, csv_path: str = "knowledge_articles.csv"):
        """
        Load knowledge articles from CSV and store in vector database
        
        Args:
            csv_path: Path to the knowledge articles CSV file
        """
        try:
            # Read the CSV file
            df = pd.read_csv(csv_path)
            logger.info(f"Loaded {len(df)} knowledge articles from {csv_path}")
            
            # Prepare documents for vector database
            documents = []
            metadatas = []
            ids = []
            
            for idx, row in df.iterrows():
                # Combine relevant fields for embedding
                content = f"{row.get('Title', '')} {row.get('Summary', '')} {row.get('Symptoms', '')} {row.get('Root_Cause', '')} {row.get('Resolution_Steps', '')}"
                
                # Clean the content
                cleaned_content = self._clean_text(content)
                
                if cleaned_content.strip():  # Only add non-empty documents
                    documents.append(cleaned_content)
                    
                    # Create metadata
                    metadata = {
                        "article_id": str(row.get('Article_ID', f'KA-{idx:04d}')),
                        "title": str(row.get('Title', '')),
                        "category": str(row.get('Category', '')),
                        "summary": str(row.get('Summary', '')),
                        "symptoms": str(row.get('Symptoms', '')),
                        "root_cause": str(row.get('Root_Cause', '')),
                        "resolution_steps": str(row.get('Resolution_Steps', '')),
                        "rollback_workaround": str(row.get('Rollback_Workaround', '')),
                        "validation": str(row.get('Validation', '')),
                        "tags": str(row.get('Tags', ''))
                    }
                    
                    metadatas.append(metadata)
                    ids.append(f"doc_{idx}")
            
            # Add documents to vector database
            if documents:
                self.collection.add(
                    documents=documents,
                    metadatas=metadatas,
                    ids=ids
                )
                logger.info(f"Successfully added {len(documents)} documents to vector database")
            else:
                logger.warning("No valid documents found to add to vector database")
                
        except Exception as e:
            logger.error(f"Error loading knowledge articles: {e}")
            raise
    
    def retrieve_relevant_articles(self, query: str, category: str = None, top_k: int = 5) -> List[Dict]:
        """
        Retrieve relevant knowledge articles based on query and optionally category
        
        Args:
            query: The search query
            category: Optional category filter
            top_k: Number of top results to return
            
        Returns:
            List of relevant articles with metadata
        """
        try:
            # Clean the query
            cleaned_query = self._clean_text(query)
            
            # Prepare where clause for category filtering
            where_clause = None
            if category and category != "Unknown":
                where_clause = {"category": category}
            
            # Search in vector database
            results = self.collection.query(
                query_texts=[cleaned_query],
                n_results=top_k,
                where=where_clause
            )
            
            # Format results
            relevant_articles = []
            if results['documents'] and results['documents'][0]:
                for i, doc in enumerate(results['documents'][0]):
                    article = {
                        "content": doc,
                        "metadata": results['metadatas'][0][i],
                        "distance": results['distances'][0][i] if 'distances' in results else None
                    }
                    relevant_articles.append(article)
            
            logger.info(f"Retrieved {len(relevant_articles)} relevant articles")
            return relevant_articles
            
        except Exception as e:
            logger.error(f"Error retrieving relevant articles: {e}")
            return []
    
    def get_article_by_id(self, article_id: str) -> Dict:
        """
        Get a specific knowledge article by ID
        
        Args:
            article_id: The article ID to retrieve
            
        Returns:
            Article metadata and content
        """
        try:
            results = self.collection.get(
                where={"article_id": article_id}
            )
            
            if results['documents']:
                return {
                    "content": results['documents'][0],
                    "metadata": results['metadatas'][0]
                }
            else:
                return None
                
        except Exception as e:
            logger.error(f"Error retrieving article by ID: {e}")
            return None
    
    def get_all_categories(self) -> List[str]:
        """Get all available categories from the knowledge base"""
        try:
            results = self.collection.get()
            categories = set()
            
            for metadata in results['metadatas']:
                if 'category' in metadata:
                    categories.add(metadata['category'])
            
            return sorted(list(categories))
            
        except Exception as e:
            logger.error(f"Error getting categories: {e}")
            return []
