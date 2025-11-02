import pandas as pd
import torch
import re
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForSeq2SeqLM,
    default_data_collator
)
from sklearn.model_selection import train_test_split
import os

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
            text,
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

class IncidentSummarizer:
    def __init__(self, model_path=None):
        """Initialize the incident summarizer with improved configuration"""
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        
        # Use better base model if no specific model provided
        self.model_name = "facebook/bart-large-cnn" if not model_path else model_path
        
        # Improved configuration
        self.MAX_INPUT_LENGTH = 1024  # Increased for better context
        self.MAX_SUMMARY_LENGTH = 128  # Allow longer summaries
        self.MIN_LENGTH = 30  # Ensure meaningful summaries
        
        try:
            # Initialize tokenizer and model with error handling
            print("Loading tokenizer and model...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
            
            # Enable gradient checkpointing for better memory efficiency
            self.model.gradient_checkpointing_enable()
            
            # Move model to device
            self.model = self.model.to(self.device)
            print("✅ Model loaded successfully")
        except Exception as e:
            print(f"❌ Error loading model: {str(e)}")
            raise
        
    def train(self, csv_path, epochs=5, batch_size=4, save_path="models/incident_summarizer"):
        print("Loading and preparing data...")
        # Load and prepare data
        df = pd.read_csv(csv_path)
        train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)
        
        # Create custom datasets
        train_dataset = CustomDataset(
            train_df['text'].values, 
            train_df['summary'].values,
            self.tokenizer,
            self.MAX_INPUT_LENGTH,
            self.MAX_SUMMARY_LENGTH
        )
        
        val_dataset = CustomDataset(
            val_df['text'].values, 
            val_df['summary'].values,
            self.tokenizer,
            self.MAX_INPUT_LENGTH,
            self.MAX_SUMMARY_LENGTH
        )
        
        # Create dataloaders
        train_loader = DataLoader(
            train_dataset, 
            batch_size=batch_size, 
            shuffle=True
        )
        
        val_loader = DataLoader(
            val_dataset, 
            batch_size=batch_size
        )
        
        print("Starting training...")
        # Training setup
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=5e-5)
        
        # Training loop
        self.model.train()
        for epoch in range(epochs):
            total_loss = 0
            for batch_idx, batch in enumerate(train_loader):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids, 
                    attention_mask=attention_mask, 
                    labels=labels
                )
                loss = outputs.loss
                
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                
                total_loss += loss.item()
                
                if batch_idx % 5 == 0:
                    print(f"Batch {batch_idx}, Loss: {loss.item():.4f}")
            
            avg_loss = total_loss / len(train_loader)
            print(f"Epoch {epoch+1}/{epochs}, Average Loss: {avg_loss:.4f}")
        
        # Save model
        if save_path:
            os.makedirs(save_path, exist_ok=True)
            self.model.save_pretrained(save_path)
            self.tokenizer.save_pretrained(save_path)
            print(f"Model saved to {save_path}")
    
def summarize(self, text):
    """Generate an enhanced summary..."""
    # These lines ARE correctly indented
    text = self._preprocess_text(text)
    if not text:
        raise ValueError("Empty or invalid input text")

    self.model.eval()
    
    inputs = self.tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=self.MAX_INPUT_LENGTH,
        return_tensors="pt",
        return_attention_mask=True
    )
    
    input_ids = inputs["input_ids"].to(self.device)
    attention_mask = inputs["attention_mask"].to(self.device)
    
    with torch.no_grad():
        generated_ids = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=self.MAX_SUMMARY_LENGTH,
            min_length=self.MIN_LENGTH,
            num_beams=5,
            length_penalty=1.5,
            early_stopping=True,
            no_repeat_ngram_size=3,
            top_k=50,
            top_p=0.95,
            temperature=0.7,
            do_sample=True
        )

    summary = self.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    return summary

    def _preprocess_text(self, text):
        """Preprocess and clean input text"""
        if not isinstance(text, str):
            return ""
            
        # Basic cleaning
        text = text.strip()
        text = re.sub(r'\s+', ' ', text)  # Remove extra whitespace
        text = text.replace('\n', ' ').replace('\r', ' ')
        
        return text
        
    def _validate_summary(self, summary):
        """Validate generated summary"""
        if not summary or not isinstance(summary, str):
            return False
            
        # Check minimum length
        if len(summary.split()) < 5:
            return False
            
        # Check for incomplete sentences
        if not summary[-1] in '.!?':
            summary += '.'
            
        return summary
        
    def _preprocess(self, batch):
        """Preprocess the data for training with improved parameters."""
        # Tokenize inputs with padding and truncation
        inputs = self.tokenizer(
            batch["text"],
            padding="max_length",
            truncation=True,
            max_length=self.MAX_INPUT_LENGTH,
            return_tensors="pt"
        )
        
        # Tokenize targets (summaries)
        targets = self.tokenizer(
            batch["summary"],
            padding="max_length",
            truncation=True,
            max_length=self.MAX_SUMMARY_LENGTH,
            return_tensors="pt"
        )
        
        # Set up labels for training
        inputs["labels"] = targets["input_ids"]
        
        # Add attention masks
        inputs["decoder_attention_mask"] = targets["attention_mask"]
        
        return inputs
    
    def _evaluate_model(self, dataloader):
        """Evaluate the model."""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                total_loss += outputs.loss.item()
        
        return {"validation_loss": total_loss / len(dataloader)}
