"""
TEXT PREPROCESSING PIPELINE
Custom Tokenization + Stopword Removal + Lemmatization
"""

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer
import pandas as pd

# Download NLTK data (pehli baar)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt', quiet=True)

class TextPreprocessor:
    """
    Complete Text Preprocessing Pipeline
    - Custom tokenization (regex based)
    - Stopword removal
    - Lemmatization
    - Optional stemming comparison
    """
    
    def __init__(self, use_custom_stopwords=False, custom_stopwords=None):
        """
        Initialize preprocessor with stopwords and lemmatizer
        """
        # Default NLTK stopwords
        self.stop_words = set(stopwords.words('english'))
        
        # Add custom stopwords if provided
        if custom_stopwords:
            self.stop_words.update(custom_stopwords)
        
        # Add some common extra stopwords
        extra_stopwords = {'would', 'could', 'should', 'might', 'must', 
                           'really', 'very', 'just', 'like', 'get', 'got'}
        self.stop_words.update(extra_stopwords)
        
        # Initialize lemmatizer and stemmer
        self.lemmatizer = WordNetLemmatizer()
        self.stemmer = PorterStemmer()
        
        print(f"✅ Initialized with {len(self.stop_words)} stopwords")
    
    def clean_text(self, text):
        """
        Step 1: Basic text cleaning
        - Convert to lowercase
        - Remove special characters
        - Remove numbers (optional)
        - Remove extra spaces
        """
        if not text or not isinstance(text, str):
            return ""
        
        # Lowercase
        text = text.lower()
        
        # Remove URLs (optional)
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)
        
        # Remove mentions and hashtags (for social media text)
        text = re.sub(r'@\w+|#\w+', '', text)
        
        # Keep only alphabets and spaces (remove numbers and punctuation)
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra spaces
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def custom_tokenize(self, text):
        """
        Step 2: Custom Tokenization using regex
        (Not using nltk.word_tokenize - manual implementation)
        """
        if not text:
            return []
        
        # Method 1: Using re.findall to extract words
        # This regex finds sequences of alphabets (including apostrophes)
        tokens = re.findall(r"[a-zA-Z]+(?:'[a-zA-Z]+)?", text)
        
        # Method 2: Alternative - split and filter (commented)
        # tokens = [word for word in text.split() if word]
        
        return tokens
    
    def remove_stopwords(self, tokens):
        """
        Step 3: Remove stopwords from token list
        """
        if not tokens:
            return []
        
        return [token for token in tokens if token not in self.stop_words]
    
    def lemmatize_tokens(self, tokens):
        """
        Step 4: Lemmatization (convert to base form)
        Example: running -> run, better -> good, went -> go
        """
        if not tokens:
            return []
        
        return [self.lemmatizer.lemmatize(token) for token in tokens]
    
    def stem_tokens(self, tokens):
        """
        Bonus: Stemming (more aggressive than lemmatization)
        Example: running -> run, studies -> studi, better -> better
        """
        if not tokens:
            return []
        
        return [self.stemmer.stem(token) for token in tokens]
    
    def preprocess(self, text, return_tokens=False, use_stemming=False):
        """
        Complete preprocessing pipeline
        
        Parameters:
        - text: input string
        - return_tokens: if True returns list, else returns joined string
        - use_stemming: if True uses stemming instead of lemmatization
        
        Returns:
        - Processed text (string or list of tokens)
        """
        # Step 1: Clean
        cleaned = self.clean_text(text)
        
        # Step 2: Custom tokenize
        tokens = self.custom_tokenize(cleaned)
        
        # Step 3: Remove stopwords
        tokens = self.remove_stopwords(tokens)
        
        # Step 4: Lemmatize or Stem
        if use_stemming:
            tokens = self.stem_tokens(tokens)
        else:
            tokens = self.lemmatize_tokens(tokens)
        
        # Return as list or joined string
        if return_tokens:
            return tokens
        return ' '.join(tokens)
    
    def compare_methods(self, text):
        """
        Bonus: Compare Raw vs Lemmatized vs Stemmed
        """
        print("\n" + "=" * 60)
        print("📊 COMPARISON: Raw vs Lemmatized vs Stemmed")
        print("=" * 60)
        
        # Raw
        print(f"\n📝 RAW TEXT:")
        print(f"   {text}")
        
        # Clean but no lemmatization
        cleaned = self.clean_text(text)
        tokens = self.custom_tokenize(cleaned)
        tokens_no_stop = self.remove_stopwords(tokens)
        print(f"\n🔧 AFTER CLEANING + STOPWORD REMOVAL:")
        print(f"   {tokens_no_stop}")
        
        # After Lemmatization
        lemmatized = self.lemmatize_tokens(tokens_no_stop)
        print(f"\n✨ AFTER LEMMATIZATION:")
        print(f"   {lemmatized}")
        
        # After Stemming
        stemmed = self.stem_tokens(tokens_no_stop)
        print(f"\n⚡ AFTER STEMMING:")
        print(f"   {stemmed}")
        
        return {
            'raw': text,
            'cleaned_tokens': tokens_no_stop,
            'lemmatized': lemmatized,
            'stemmed': stemmed
        }
    
    def process_batch(self, texts, use_stemming=False):
        """
        Bonus: Process multiple texts at once
        """
        results = []
        for text in texts:
            processed = self.preprocess(text, use_stemming=use_stemming)
            results.append({
                'original': text,
                'processed': processed,
                'word_count': len(processed.split())
            })
        return pd.DataFrame(results)


# For testing directly
if __name__ == "__main__":
    print("Testing Text Preprocessor...")
    preprocessor = TextPreprocessor()
    
    test_text = "I am loving the new AI tools! They are running amazingly well."
    result = preprocessor.preprocess(test_text)
    print(f"\nOriginal: {test_text}")
    print(f"Processed: {result}")