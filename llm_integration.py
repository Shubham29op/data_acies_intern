import google.generativeai as genai
import os
from typing import List, Dict, Optional
import logging
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logger = logging.getLogger(__name__)

class GeminiLLM:
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize Gemini LLM integration
        
        Args:
            api_key: Google Gemini API key (if not provided, will try to get from environment)
        """
        self.api_key = api_key or os.getenv('GOOGLE_API_KEY')
        if not self.api_key:
            raise ValueError("Google API key is required. Set GOOGLE_API_KEY environment variable or pass it to the constructor.")
        
        # Configure Gemini
        genai.configure(api_key=self.api_key)
        
        # Initialize the model
        try:
            self.model = genai.GenerativeModel('gemini-pro')
            logger.info("Successfully initialized Gemini model")
        except Exception as e:
            logger.error(f"Error initializing Gemini model: {e}")
            raise
    
    def generate_response(self, 
                         incident_description: str, 
                         classification: Dict[str, str], 
                         relevant_articles: List[Dict],
                         max_tokens: int = 1000) -> Dict[str, str]:
        """
        Generate a response using Gemini based on incident description and relevant knowledge articles
        
        Args:
            incident_description: The incident description
            classification: Dictionary with category and subcategory
            relevant_articles: List of relevant knowledge articles
            max_tokens: Maximum tokens for the response
            
        Returns:
            Dictionary containing the generated response and metadata
        """
        try:
            # Prepare the context from relevant articles
            context = self._prepare_context(relevant_articles)
            
            # Create the prompt
            prompt = self._create_prompt(incident_description, classification, context)
            
            # Generate response
            response = self.model.generate_content(prompt)
            
            # Extract the response text
            response_text = response.text if hasattr(response, 'text') else str(response)
            
            return {
                "response": response_text,
                "classification": classification,
                "articles_used": len(relevant_articles),
                "model": "gemini-pro"
            }
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return {
                "response": f"I apologize, but I encountered an error while generating a response: {str(e)}. Please try again or contact support.",
                "classification": classification,
                "articles_used": 0,
                "model": "gemini-pro",
                "error": str(e)
            }
    
    def _prepare_context(self, relevant_articles: List[Dict]) -> str:
        """
        Prepare context from relevant knowledge articles
        
        Args:
            relevant_articles: List of relevant articles
            
        Returns:
            Formatted context string
        """
        if not relevant_articles:
            return "No relevant knowledge articles found."
        
        context_parts = []
        
        for i, article in enumerate(relevant_articles[:3], 1):  # Limit to top 3 articles
            metadata = article.get('metadata', {})
            
            article_context = f"Knowledge Article {i}:\n"
            article_context += f"Title: {metadata.get('title', 'N/A')}\n"
            article_context += f"Category: {metadata.get('category', 'N/A')}\n"
            article_context += f"Summary: {metadata.get('summary', 'N/A')}\n"
            
            if metadata.get('symptoms'):
                article_context += f"Symptoms: {metadata.get('symptoms')}\n"
            
            if metadata.get('root_cause'):
                article_context += f"Root Cause: {metadata.get('root_cause')}\n"
            
            if metadata.get('resolution_steps'):
                article_context += f"Resolution Steps: {metadata.get('resolution_steps')}\n"
            
            if metadata.get('rollback_workaround'):
                article_context += f"Rollback/Workaround: {metadata.get('rollback_workaround')}\n"
            
            if metadata.get('validation'):
                article_context += f"Validation: {metadata.get('validation')}\n"
            
            context_parts.append(article_context)
        
        return "\n\n".join(context_parts)
    
    def _create_prompt(self, 
                      incident_description: str, 
                      classification: Dict[str, str], 
                      context: str) -> str:
        """
        Create a comprehensive prompt for the LLM
        
        Args:
            incident_description: The incident description
            classification: Dictionary with category and subcategory
            context: Formatted context from knowledge articles
            
        Returns:
            Complete prompt string
        """
        prompt = f"""You are an IT support specialist with access to a knowledge base. Your task is to provide a helpful and accurate response to an IT incident based on the available knowledge articles.

INCIDENT INFORMATION:
Description: {incident_description}
Category: {classification.get('category', 'Unknown')}
Subcategory: {classification.get('subcategory', 'Unknown')}

KNOWLEDGE BASE CONTEXT:
{context}

INSTRUCTIONS:
1. Analyze the incident description and classification
2. Use the provided knowledge articles to formulate a comprehensive response
3. If the knowledge articles are relevant, provide specific resolution steps
4. If no relevant articles are found, provide general guidance based on the category
5. Be professional, clear, and actionable in your response
6. Include any relevant troubleshooting steps, workarounds, or escalation procedures
7. If the issue requires escalation, clearly state when and to whom

Please provide a detailed response that includes:
- A brief analysis of the issue
- Specific resolution steps (if available from knowledge base)
- Any workarounds or temporary solutions
- Validation steps to confirm resolution
- Escalation information if needed

RESPONSE:"""

        return prompt
    
    def generate_simple_response(self, query: str, context: str = "") -> str:
        """
        Generate a simple response for general queries
        
        Args:
            query: The user query
            context: Optional context information
            
        Returns:
            Generated response text
        """
        try:
            prompt = f"""You are a helpful IT support assistant. Please provide a clear and helpful response to the following query.

Query: {query}

{context if context else ""}

Please provide a helpful response:"""

            response = self.model.generate_content(prompt)
            return response.text if hasattr(response, 'text') else str(response)
            
        except Exception as e:
            logger.error(f"Error generating simple response: {e}")
            return f"I apologize, but I encountered an error: {str(e)}. Please try again."
    
    def test_connection(self) -> bool:
        """
        Test the connection to Gemini API
        
        Returns:
            True if connection is successful, False otherwise
        """
        try:
            response = self.model.generate_content("Hello, this is a test message.")
            return True
        except Exception as e:
            logger.error(f"Connection test failed: {e}")
            return False
