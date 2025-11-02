import pandas as pd
import torch
import re
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sklearn.model_selection import train_test_split
import os
import warnings

# Suppress Hugging Face's "Some weights were not initialized" warning, which is expected.
warnings.filterwarnings("ignore", message="Some weights of the model checkpoint at .* were not used when initializing .*")
warnings.filterwarnings("ignore", message=".* is a deprecated arguments and will be removed in a future version of Transformers, use .* instead.")


#==============================================================================
# CLASS 1: IncidentDataProcessor
# - Cleans and enriches the raw incident data.
#==============================================================================
class IncidentDataProcessor:
    def __init__(self):
        self.categories = {
            'network': ['connectivity', 'wifi', 'internet', 'network', 'vpn', 'connection'],
            'hardware': ['printer', 'monitor', 'device', 'laptop', 'desktop', 'hardware'],
            'software': ['application', 'software', 'program', 'app', 'installation', 'crash'],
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
        if not isinstance(text, str): return ""
        text = text.lower()
        text = re.sub(r'\s+', ' ', text).strip()
        text = re.sub(r'[^\w\s.,!?-]', '', text)
        return text

    def detect_category(self, text):
        text = text.lower()
        for category, keywords in self.categories.items():
            if any(keyword in text for keyword in keywords):
                return category
        return 'general' # Default category

    def detect_priority(self, text):
        text = text.lower()
        for level, keywords in self.priority_keywords.items():
            if any(keyword in text for keyword in keywords):
                return level
        return 'P3' # Default priority

    def process_dataset(self, df):
        print("🔄 Processing incident dataset...")
        df['text'] = df['text'].apply(self.clean_text)
        df['summary'] = df['summary'].apply(self.clean_text)
        df = df[(df['text'].str.len() > 10) & (df['summary'].str.len() > 5)].copy()
        
        df['category'] = df['text'].apply(self.detect_category)
        df['priority'] = df['text'].apply(self.detect_priority)
        
        # We will use the original summary for training, not an enhanced one
        print("✅ Dataset processed successfully.")
        return df

#==============================================================================
# CLASS 2: CustomDataset
# - Converts a pandas DataFrame into a PyTorch Dataset.
#==============================================================================
class CustomDataset(Dataset):
    def __init__(self, texts, summaries, tokenizer, max_input_length, max_summary_length):
        self.texts = texts
        self.summaries = summaries
        self.tokenizer = tokenizer
        self.max_input_length = max_input_length
        self.max_summary_length = max_summary_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        summary = str(self.summaries[idx])

        inputs = self.tokenizer(
            "summarize: " + text, # Prefix for T5-style models
            padding="max_length",
            truncation=True,
            max_length=self.max_input_length,
            return_tensors="pt"
        )
        targets = self.tokenizer(
            summary,
            padding="max_length",
            truncation=True,
            max_length=self.max_summary_length,
            return_tensors="pt"
        )
        return {
            "input_ids": inputs["input_ids"].squeeze(),
            "attention_mask": inputs["attention_mask"].squeeze(),
            "labels": targets["input_ids"].squeeze()
        }

#==============================================================================
# CLASS 3: IncidentSummarizer
# - Handles the model training and summarization inference.
#==============================================================================
class IncidentSummarizer:
    def __init__(self, model_path=None):
        self.device = "cpu"  # Forcing CPU usage as requested
        print(f"Using device: {self.device}")
        
        # --- KEY CHANGE: Using a smaller, faster model for CPU training ---
        self.model_name = "sshleifer/distilbart-cnn-6-6" if not model_path else model_path
        print(f"Using model: {self.model_name}")
        
        self.MAX_INPUT_LENGTH = 512
        self.MAX_SUMMARY_LENGTH = 128
        self.MIN_LENGTH = 20
        
        try:
            print("Loading tokenizer and model...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
            self.model = self.model.to(self.device)
            print("✅ Model loaded successfully")
        except Exception as e:
            print(f"❌ Error loading model: {str(e)}")
            raise
            
    def train(self, df, epochs=3, batch_size=2, save_path="models/incident_summarizer_cpu"):
        print("\nSplitting data...")
        train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)
        
        train_dataset = CustomDataset(
            train_df['text'].values, train_df['summary'].values, self.tokenizer,
            self.MAX_INPUT_LENGTH, self.MAX_SUMMARY_LENGTH
        )
        val_dataset = CustomDataset(
            val_df['text'].values, val_df['summary'].values, self.tokenizer,
            self.MAX_INPUT_LENGTH, self.MAX_SUMMARY_LENGTH
        )
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        print(f"Starting training for {epochs} epochs...")
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=5e-5)
        
        self.model.train()
        for epoch in range(epochs):
            total_loss = 0
            for batch_idx, batch in enumerate(train_loader):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(
                    input_ids=input_ids, attention_mask=attention_mask, labels=labels
                )
                loss = outputs.loss
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                if batch_idx % 2 == 0:
                    print(f"  Epoch {epoch+1}, Batch {batch_idx}, Loss: {loss.item():.4f}")
            
            avg_loss = total_loss / len(train_loader)
            print(f"--- Epoch {epoch+1}/{epochs} Finished --- Average Loss: {avg_loss:.4f} ---")
        
        if save_path:
            print(f"\nSaving model to {save_path}...")
            os.makedirs(save_path, exist_ok=True)
            self.model.save_pretrained(save_path)
            self.tokenizer.save_pretrained(save_path)
            print(f"✅ Model saved successfully")

    def summarize(self, text):
        print("\nGenerating summary...")
        self.model.eval()
        inputs = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.MAX_INPUT_LENGTH,
            return_tensors="pt"
        ).to(self.device)
        
        with torch.no_grad():
            generated_ids = self.model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_length=self.MAX_SUMMARY_LENGTH,
                min_length=self.MIN_LENGTH,
                num_beams=4,
                early_stopping=True
            )
        return self.tokenizer.decode(generated_ids[0], skip_special_tokens=True)

#==============================================================================
# MAIN EXECUTION BLOCK
#==============================================================================
if __name__ == "__main__":
    # --- Step 1: Load your dataset from a CSV file ---
    print("--- Step 1: Loading data from CSV ---")
    
    # --- IMPORTANT ---
    # Change 'your_dataset.csv' to the actual name of your CSV file.
    # The CSV file should have two columns: 'text' and 'summary'.
    csv_file_path = 'incident_summaries.csv' 
    
    try:
        df_raw = pd.read_csv(csv_file_path)
        # Verify required columns exist
        if 'text' not in df_raw.columns or 'summary' not in df_raw.columns:
            raise ValueError("CSV must contain 'text' and 'summary' columns.")
            
    except FileNotFoundError:
        print(f"❌ ERROR: The file '{csv_file_path}' was not found.")
        print("Please make sure your CSV file is in the same directory as the script, or provide the full path.")
        exit() # Exit the script if the file doesn't exist
    except Exception as e:
        print(f"❌ An error occurred while reading the CSV: {e}")
        exit()

    # --- Step 2: Process the raw data ---
    print("\n--- Step 2: Processing raw data ---")
    processor = IncidentDataProcessor()
    processed_df = processor.process_dataset(df_raw)
    
    print("\n📊 Processed Data Statistics:")
    print(f"Total examples: {len(processed_df)}")
    print("\nCategory distribution:")
    print(processed_df['category'].value_counts())
    print("\nPriority distribution:")
    print(processed_df['priority'].value_counts())
    
    # --- Step 3: Initialize and Train the Summarizer ---
    print("\n--- Step 3: Initializing and Training Model ---")
    summarizer = IncidentSummarizer()
    summarizer.train(processed_df, epochs=3, batch_size=2)
    
    # --- Step 4: Test the trained model ---
    print("\n--- Step 4: Testing the fine-tuned model ---")
    test_incident = "Multiple users are complaining that the shared network drive is not accessible. They receive a 'permission denied' error when trying to open files. This is affecting the marketing team who need access for an important campaign. The problem has been ongoing for the last hour."
    
    generated_summary = summarizer.summarize(test_incident)
    
    print(f"\nOriginal Incident:\n{test_incident}")
    print(f"\nGenerated Summary:\n{generated_summary}")

