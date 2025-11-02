"""
Enhanced data processor for incident summarization
"""
import pandas as pd
from sklearn.model_selection import train_test_split
import re
import numpy as np

class IncidentDataProcessor:
    def __init__(self):
        self.categories = {
            'network': ['connectivity', 'wifi', 'internet', 'network', 'vpn', 'connection'],
            'hardware': ['printer', 'monitor', 'device', 'laptop', 'desktop', 'hardware'],
            'software': ['application', 'software', 'program', 'app', 'installation'],
            'access': ['login', 'password', 'access', 'credential', 'authentication'],
            'email': ['email', 'outlook', 'mail', 'smtp'],
            'performance': ['slow', 'speed', 'performance', 'loading', 'freeze']
        }
        
        self.priority_keywords = {
            'P1': ['urgent', 'critical', 'emergency', 'production', 'outage', 'down'],
            'P2': ['important', 'affected', 'error', 'failed', 'issue'],
            'P3': ['problem', 'difficulty', 'slow', 'inconvenient'],
            'P4': ['request', 'question', 'help', 'assistance']
        }

    def clean_text(self, text):
        """Clean and normalize text"""
        if not isinstance(text, str):
            return ""
        
        # Basic cleaning
        text = re.sub(r'\s+', ' ', text)  # Remove extra whitespace
        text = text.strip()
        text = re.sub(r'[^\w\s.,!?-]', '', text)  # Remove special characters
        
        return text

    def detect_category(self, text):
        """Detect incident category based on keywords"""
        text = text.lower()
        scores = {cat: 0 for cat in self.categories}
        
        for category, keywords in self.categories.items():
            for keyword in keywords:
                if keyword in text:
                    scores[category] += 1
                    
        return max(scores.items(), key=lambda x: x[1])[0]

    def detect_priority(self, text):
        """Detect incident priority based on keywords and rules"""
        text = text.lower()
        scores = {level: 0 for level in self.priority_keywords}
        
        for level, keywords in self.priority_keywords.items():
            for keyword in keywords:
                if keyword in text:
                    scores[level] += 1
                    
        # Default to P3 if no clear priority detected
        return max(scores.items(), key=lambda x: x[1])[0] if any(scores.values()) else 'P3'

    def enhance_summary(self, text, summary, category, priority):
        """Create an enhanced summary with category and priority context"""
        # Add category and priority prefix if not already present
        if not summary.startswith(f'[{category.upper()}]'):
            summary = f'[{category.upper()}][{priority}] {summary}'
        
        return summary

    def process_dataset(self, input_path, output_path):
        """Process and enhance the incident dataset"""
        print("🔄 Processing incident dataset...")
        
        try:
            # Read dataset
            df = pd.read_csv(input_path)
            
            # Clean and process
            df['text'] = df['text'].apply(self.clean_text)
            df['summary'] = df['summary'].apply(self.clean_text)
            
            # Remove invalid entries
            df = df[
                (df['text'].str.len() > 50) &  # Remove too short incidents
                (df['text'].str.len() < 2000) &  # Remove too long incidents
                (df['summary'].str.len() > 20)  # Ensure meaningful summaries
            ]
            
            # Add categories and priorities
            df['category'] = df['text'].apply(self.detect_category)
            df['priority'] = df['text'].apply(self.detect_priority)
            
            # Enhance summaries
            df['enhanced_summary'] = df.apply(
                lambda row: self.enhance_summary(
                    row['text'], 
                    row['summary'], 
                    row['category'], 
                    row['priority']
                ),
                axis=1
            )
            
            # Save processed dataset
            df.to_csv(output_path, index=False)
            print(f"✅ Enhanced dataset saved to {output_path}")
            
            # Print statistics
            print("\n📊 Dataset Statistics:")
            print(f"Total examples: {len(df)}")
            print("\nCategory distribution:")
            print(df['category'].value_counts())
            print("\nPriority distribution:")
            print(df['priority'].value_counts())
            
            return True
            
        except Exception as e:
            print(f"❌ Error processing dataset: {str(e)}")
            return False

if __name__ == "__main__":
    processor = IncidentDataProcessor()
    processor.process_dataset('incident_summaries.csv', 'enhanced_incidents.csv')
