"""
YouTube Comment Sentiment Analysis - Model Training Module
This module handles data preprocessing, model training, and evaluation.
"""

import os
import sys
import pandas as pd
import numpy as np
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
try:
    from sentence_transformers import SentenceTransformer
    BERT_AVAILABLE = True
except ImportError:
    BERT_AVAILABLE = False
    print("⚠️ Warning: BERT model not available. Using baseline model only.")
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
def download_nltk_data():
    """Download required NLTK data for text processing."""
    try:
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
        nltk.download('omw-1.4', quiet=True)
        print("✅ NLTK data downloaded successfully")
    except Exception as e:
        print(f"⚠️ Warning: Could not download NLTK data: {e}")

class YouTubeCommentProcessor:
    """Class for preprocessing YouTube comments."""
    
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        # Add common social media words to stopwords
        self.stop_words.update(['youtube', 'video', 'watch', 'subscribe', 'like', 'comment'])
        
    def clean_text(self, text):
        """
        Clean and preprocess text data.
        
        Args:
            text (str): Raw text to clean
            
        Returns:
            str: Cleaned text
        """
        if pd.isna(text) or text == '':
            return ''
            
        # Convert to lowercase
        text = str(text).lower()
        
        # Remove URLs
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove numbers
        text = re.sub(r'\d+', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove punctuation
        text = text.translate(str.maketrans('', '', string.punctuation))
        
        # Remove emojis
        emoji_pattern = re.compile("["
            u"\U0001F600-\U0001F64F"  # emoticons
            u"\U0001F300-\U0001F5FF"  # symbols & pictographs
            u"\U0001F680-\U0001F6FF"  # transport & map symbols
            u"\U0001F1E0-\U0001F1FF"  # flags (iOS)
            u"\U00002702-\U000027B0"
            u"\U000024C2-\U0001F251"
            "]+", flags=re.UNICODE)
        text = emoji_pattern.sub(r'', text)
        
        return text.strip()
    
    def tokenize_and_lemmatize(self, text):
        """
        Tokenize and lemmatize text.
        
        Args:
            text (str): Cleaned text
            
        Returns:
            str: Processed text
        """
        if not text:
            return ''
            
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords and lemmatize
        processed_tokens = []
        for token in tokens:
            if token not in self.stop_words and len(token) > 2:
                lemmatized = self.lemmatizer.lemmatize(token)
                processed_tokens.append(lemmatized)
        
        return ' '.join(processed_tokens)
    
    def preprocess_data(self, df):
        """
        Preprocess the entire dataset.
        
        Args:
            df (pd.DataFrame): Raw dataset
            
        Returns:
            pd.DataFrame: Preprocessed dataset
        """
        print("🔄 Starting data preprocessing...")
        
        # Clean text
        df['cleaned_text'] = df['text'].apply(self.clean_text)
        
        # Tokenize and lemmatize
        df['processed_text'] = df['cleaned_text'].apply(self.tokenize_and_lemmatize)
        
        # Remove empty processed texts
        df = df[df['processed_text'].str.len() > 0]
        
        print(f"✅ Preprocessing complete. {len(df)} comments processed.")
        return df

def create_sample_dataset():
    """
    Create a sample YouTube comments dataset for demonstration.
    Returns a DataFrame with text and sentiment columns.
    """
    print("📊 Creating sample YouTube comments dataset...")
    
    # Sample positive comments
    positive_comments = [
        "This video is absolutely amazing! Great content and very informative.",
        "Love this channel! Keep up the excellent work.",
        "Fantastic tutorial! Helped me understand everything clearly.",
        "Amazing video! Thank you for sharing this valuable information.",
        "This is the best explanation I've ever seen. Perfect!",
        "Incredible work! You're doing an outstanding job.",
        "Brilliant content! This channel is a gem.",
        "Excellent video! Very well explained and easy to follow.",
        "Outstanding quality! This is exactly what I was looking for.",
        "Perfect! This video solved all my problems. Thank you!",
        "Awesome content! You're the best teacher ever.",
        "This is incredible! I learned so much from this video.",
        "Fantastic! Keep making these amazing videos.",
        "Excellent work! This is pure gold content.",
        "Amazing! This video changed my perspective completely.",
        "Outstanding! You have a gift for explaining complex topics.",
        "Brilliant! This is exactly what I needed to see.",
        "Perfect explanation! You're a natural teacher.",
        "Incredible content! This channel is a treasure.",
        "Excellent! This video exceeded all my expectations."
    ]
    
    # Sample negative comments
    negative_comments = [
        "This video is terrible. Complete waste of time.",
        "Worst explanation ever. Couldn't understand anything.",
        "This is garbage content. Don't waste your time.",
        "Terrible video! Nothing useful here at all.",
        "Awful quality. This channel is not worth watching.",
        "Disappointing content. Expected much better.",
        "This is rubbish! Complete failure.",
        "Horrible video! Worst tutorial I've ever seen.",
        "Terrible explanation. This doesn't help at all.",
        "Awful content! This is a complete disaster.",
        "This is the worst video ever made.",
        "Terrible quality! Nothing good about this.",
        "Disgusting content. This is pure trash.",
        "Horrible! This video is a complete mess.",
        "Terrible work! This is not worth watching.",
        "Awful! This is the worst explanation possible.",
        "Disappointing! This video is a complete failure.",
        "Horrible content! This is pure garbage.",
        "Terrible! This is the worst tutorial ever.",
        "Awful! This video is a complete disaster."
    ]
    
    # Sample neutral comments
    neutral_comments = [
        "This video is okay. Nothing special but not bad either.",
        "Average content. Could be better but not terrible.",
        "This is fine. Nothing extraordinary but not bad.",
        "Decent video. It's okay but not amazing.",
        "This is alright. Standard quality content.",
        "Average explanation. It's okay but not great.",
        "This is decent. Nothing to complain about.",
        "Fine video. It's okay but not exceptional.",
        "This is okay. Standard tutorial quality.",
        "Decent content. Nothing special but acceptable.",
        "This is fine. Average quality video.",
        "Okay video. Nothing remarkable but not bad.",
        "This is alright. Standard content quality.",
        "Decent explanation. It's okay but not outstanding.",
        "This is fine. Nothing to get excited about.",
        "Average video. It's okay but not great.",
        "This is decent. Standard tutorial quality.",
        "Fine content. Nothing special but acceptable.",
        "This is okay. Average quality explanation.",
        "Decent video. It's alright but not amazing."
    ]
    
    # Create DataFrame
    data = []
    
    for comment in positive_comments:
        data.append({'text': comment, 'sentiment': 'positive'})
    
    for comment in negative_comments:
        data.append({'text': comment, 'sentiment': 'negative'})
    
    for comment in neutral_comments:
        data.append({'text': comment, 'sentiment': 'neutral'})
    
    df = pd.DataFrame(data)
    
    # Shuffle the dataset
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"✅ Sample dataset created with {len(df)} comments")
    print(f"📊 Sentiment distribution:")
    print(df['sentiment'].value_counts())
    
    return df

class SentimentModelTrainer:
    """Class for training sentiment analysis models."""
    
    def __init__(self):
        self.tfidf_vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        self.logistic_model = LogisticRegression(random_state=42, max_iter=1000)
        self.bert_model = None
        self.is_trained = False
        
    def train_baseline_model(self, X_train, y_train, X_test, y_test):
        """
        Train baseline TF-IDF + Logistic Regression model.
        
        Args:
            X_train, X_test: Training and test features
            y_train, y_test: Training and test labels
            
        Returns:
            dict: Model performance metrics
        """
        print("🔄 Training baseline TF-IDF + Logistic Regression model...")
        
        # Fit TF-IDF vectorizer
        X_train_tfidf = self.tfidf_vectorizer.fit_transform(X_train)
        X_test_tfidf = self.tfidf_vectorizer.transform(X_test)
        
        # Train logistic regression
        self.logistic_model.fit(X_train_tfidf, y_train)
        
        # Make predictions
        y_pred = self.logistic_model.predict(X_test_tfidf)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"✅ Baseline model trained successfully!")
        print(f"📊 Accuracy: {accuracy:.4f}")
        
        return {
            'model': 'TF-IDF + Logistic Regression',
            'accuracy': accuracy,
            'predictions': y_pred,
            'classification_report': classification_report(y_test, y_pred)
        }
    
    def train_bert_model(self, X_train, y_train, X_test, y_test):
        """
        Train BERT-based sentiment analysis model.
        
        Args:
            X_train, X_test: Training and test features
            y_train, y_test: Training and test labels
            
        Returns:
            dict: Model performance metrics
        """
        if not BERT_AVAILABLE:
            print("⚠️ BERT model not available. Using baseline model...")
            return self.train_baseline_model(X_train, y_train, X_test, y_test)
            
        print("🔄 Training BERT-based model...")
        
        try:
            # Load pre-trained BERT model
            self.bert_model = SentenceTransformer('all-MiniLM-L6-v2')
            
            # Generate embeddings
            print("🔄 Generating BERT embeddings...")
            X_train_embeddings = self.bert_model.encode(X_train)
            X_test_embeddings = self.bert_model.encode(X_test)
            
            # Train logistic regression on BERT embeddings
            bert_logistic = LogisticRegression(random_state=42, max_iter=1000)
            bert_logistic.fit(X_train_embeddings, y_train)
            
            # Make predictions
            y_pred = bert_logistic.predict(X_test_embeddings)
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            
            print(f"✅ BERT model trained successfully!")
            print(f"📊 Accuracy: {accuracy:.4f}")
            
            return {
                'model': 'BERT + Logistic Regression',
                'accuracy': accuracy,
                'predictions': y_pred,
                'classification_report': classification_report(y_test, y_pred),
                'bert_model': self.bert_model,
                'logistic_model': bert_logistic
            }
            
        except Exception as e:
            print(f"⚠️ Warning: Could not train BERT model: {e}")
            print("🔄 Falling back to baseline model...")
            return self.train_baseline_model(X_train, y_train, X_test, y_test)
    
    def save_model(self, model_path='sentiment_model.pkl'):
        """
        Save the trained model and vectorizer.
        
        Args:
            model_path (str): Path to save the model
        """
        try:
            model_data = {
                'tfidf_vectorizer': self.tfidf_vectorizer,
                'logistic_model': self.logistic_model,
                'bert_model': self.bert_model,
                'is_trained': self.is_trained
            }
            
            joblib.dump(model_data, model_path)
            print(f"✅ Model saved to {model_path}")
            
        except Exception as e:
            print(f"❌ Error saving model: {e}")

def main():
    """Main function to run the complete training pipeline."""
    print("🚀 Starting YouTube Comment Sentiment Analysis Training Pipeline")
    print("=" * 60)
    
    # Download NLTK data
    download_nltk_data()
    
    # Create sample dataset
    df = create_sample_dataset()
    
    # Save dataset
    df.to_csv('data/youtube_comments.csv', index=False)
    print("💾 Dataset saved to data/youtube_comments.csv")
    
    # Initialize processor and trainer
    processor = YouTubeCommentProcessor()
    trainer = SentimentModelTrainer()
    
    # Preprocess data
    df_processed = processor.preprocess_data(df)
    
    # Prepare features and labels
    X = df_processed['processed_text']
    y = df_processed['sentiment']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"📊 Training set: {len(X_train)} samples")
    print(f"📊 Test set: {len(X_test)} samples")
    
    # Train baseline model
    baseline_results = trainer.train_baseline_model(X_train, y_train, X_test, y_test)
    
    # Train BERT model
    bert_results = trainer.train_bert_model(X_train, y_train, X_test, y_test)
    
    # Compare models
    print("\n📊 Model Comparison:")
    print(f"Baseline Model Accuracy: {baseline_results['accuracy']:.4f}")
    print(f"BERT Model Accuracy: {bert_results['accuracy']:.4f}")
    
    # Save the best model
    trainer.save_model('sentiment_model.pkl')
    
    print("\n✅ Training pipeline completed successfully!")
    print("🎯 Ready for sentiment analysis!")

if __name__ == "__main__":
    main()
