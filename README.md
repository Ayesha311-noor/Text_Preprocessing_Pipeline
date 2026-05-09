# Text Preprocessing Pipeline

## Task 2 - Custom Tokenization, Stopword Removal, Lemmatization

### Features Implemented

✅ **Custom Tokenization** (Using regex - not default library tokenizer)
✅ **Stopword Removal** (NLTK + custom stopwords)
✅ **Lemmatization** (WordNetLemmatizer)
✅ **Modular Pipeline** (Class-based reusable code)
✅ **Edge Cases Handling** (empty input, special characters)

### Bonus Features

✅ Raw vs Lemmatized vs Stemmed comparison
✅ Batch processing from CSV
✅ Export results to CSV
✅ CLI menu system
✅ Logging each step

### How to Run

1. Install requirements:
```bash
pip install -r requirements.txt
Run the main program:

bash
python main.py
Example
Input:

text
I am loving the new AI tools! They are running amazingly well.
Output:

text
Step 1 (Clean): i am loving the new ai tools they are running amazingly well
Step 2 (Tokenize): ['i', 'am', 'loving', 'the', 'new', 'ai', 'tools', 'they', 'are', 'running', 'amazingly', 'well']
Step 3 (Remove stopwords): ['loving', 'new', 'ai', 'tools', 'running', 'amazingly', 'well']
Step 4 (Lemmatize): ['loving', 'new', 'ai', 'tool', 'running', 'amazingly', 'well']

FINAL OUTPUT: loving new ai tool running amazingly well