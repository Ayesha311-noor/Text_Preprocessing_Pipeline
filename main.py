"""
TEXT PREPROCESSING PIPELINE - CLI MENU
Task 2: Custom Tokenization, Stopword Removal, Lemmatization
"""

from preprocessing import TextPreprocessor
import pandas as pd
import os

def main():
    print("=" * 60)
    print("🧹 TEXT PREPROCESSING PIPELINE")
    print("=" * 60)
    print("\nFeatures:")
    print("  • Custom Tokenization (Regex-based)")
    print("  • Stopword Removal (NLTK + Custom)")
    print("  • Lemmatization (WordNet)")
    print("  • Stemming Support (Bonus)")
    print("  • Batch Processing (Bonus)")
    print("=" * 60)
    
    # Initialize preprocessor
    preprocessor = TextPreprocessor()
    
    # Create output directory
    os.makedirs('output', exist_ok=True)
    
    while True:
        print("\n" + "-" * 40)
        print("📋 MENU")
        print("-" * 40)
        print("1. Single Text Processing")
        print("2. Compare Methods (Raw vs Lemma vs Stem)")
        print("3. Batch Processing (from CSV)")
        print("4. Export Results to CSV")
        print("5. View Sample Output")
        print("6. Exit")
        print("-" * 40)
        
        choice = input("Enter your choice (1-6): ").strip()
        
        # ============================================
        # OPTION 1: Single Text Processing
        # ============================================
        if choice == '1':
            print("\n" + "=" * 40)
            print("SINGLE TEXT PROCESSING")
            print("=" * 40)
            
            text = input("\nEnter your text: ").strip()
            
            if not text:
                print("❌ Empty input! Please enter some text.")
                continue
            
            print("\n[1] Use Lemmatization (Default)")
            print("[2] Use Stemming")
            
            method = input("Choose method (1/2): ").strip()
            use_stemming = (method == '2')
            
            # Process
            processed = preprocessor.preprocess(text, use_stemming=use_stemming)
            tokens = preprocessor.preprocess(text, return_tokens=True, use_stemming=use_stemming)
            
            # Display results
            print("\n" + "=" * 50)
            print("📊 RESULTS")
            print("=" * 50)
            print(f"\n📝 ORIGINAL TEXT:")
            print(f"   {text}")
            print(f"\n🔧 CLEANED TEXT:")
            cleaned = preprocessor.clean_text(text)
            print(f"   {cleaned}")
            print(f"\n📦 TOKENS (After stopword removal):")
            print(f"   {tokens}")
            print(f"\n✨ PROCESSED TEXT:")
            print(f"   {processed}")
            print(f"\n📊 Statistics:")
            print(f"   Original words: {len(text.split())}")
            print(f"   Processed words: {len(processed.split())}")
            print(f"   Words removed: {len(text.split()) - len(processed.split())}")
        
        # ============================================
        # OPTION 2: Compare Methods
        # ============================================
        elif choice == '2':
            print("\n" + "=" * 40)
            print("COMPARE METHODS")
            print("=" * 40)
            
            text = input("\nEnter text to compare: ").strip()
            
            if not text:
                print("❌ Empty input!")
                continue
            
            preprocessor.compare_methods(text)
        
        # ============================================
        # OPTION 3: Batch Processing
        # ============================================
        elif choice == '3':
            print("\n" + "=" * 40)
            print("BATCH PROCESSING")
            print("=" * 40)
            
            print("\nEnter texts (one per line, type 'done' to finish):")
            texts = []
            while True:
                line = input()
                if line.lower() == 'done':
                    break
                if line.strip():
                    texts.append(line.strip())
            
            if not texts:
                print("❌ No texts entered!")
                continue
            
            print("\n[1] Use Lemmatization")
            print("[2] Use Stemming")
            
            method = input("Choose (1/2): ").strip()
            use_stemming = (method == '2')
            
            print("\n⏳ Processing...")
            results_df = preprocessor.process_batch(texts, use_stemming=use_stemming)
            
            print("\n📊 RESULTS:")
            print(results_df.to_string(index=False))
            
            # Save to CSV
            output_path = 'output/batch_results.csv'
            results_df.to_csv(output_path, index=False)
            print(f"\n💾 Results saved to: {output_path}")
        
        # ============================================
        # OPTION 4: Export Sample Results
        # ============================================
        elif choice == '4':
            print("\n" + "=" * 40)
            print("EXPORT RESULTS TO CSV")
            print("=" * 40)
            
            # Sample texts for export
            sample_texts = [
                "I am loving the new AI tools! They are running amazingly well.",
                "The quick brown fox jumps over the lazy dog.",
                "This is an example of text preprocessing pipeline in action.",
                "Running, jumping, and playing are fun activities for children.",
                "The movie was not that good but the acting was great.",
                "I couldn't believe what I was seeing! Amazing performance!",
                "She is running faster than ever before.",
                "These tools are really helpful for data scientists.",
                "I hate when this happens to me every single time.",
                "The weather today is beautiful and sunny."
            ]
            
            print("\n📝 Processing sample texts...")
            
            results = []
            for text in sample_texts:
                # Get all versions
                cleaned = preprocessor.clean_text(text)
                tokens_raw = preprocessor.custom_tokenize(cleaned)
                tokens_no_stop = preprocessor.remove_stopwords(tokens_raw)
                lemmatized = preprocessor.lemmatize_tokens(tokens_no_stop)
                stemmed = preprocessor.stem_tokens(tokens_no_stop)
                
                results.append({
                    'original': text,
                    'cleaned': cleaned,
                    'tokens_after_stopword_removal': ' '.join(tokens_no_stop),
                    'lemmatized': ' '.join(lemmatized),
                    'stemmed': ' '.join(stemmed),
                    'original_word_count': len(text.split()),
                    'processed_word_count': len(lemmatized)
                })
            
            df = pd.DataFrame(results)
            output_path = 'output/preprocessing_comparison.csv'
            df.to_csv(output_path, index=False)
            
            print(f"\n✅ Results exported to: {output_path}")
            print("\n📊 PREVIEW:")
            print(df[['original', 'lemmatized']].head().to_string(index=False))
        
        # ============================================
        # OPTION 5: View Sample Output
        # ============================================
        elif choice == '5':
            print("\n" + "=" * 40)
            print("SAMPLE OUTPUT")
            print("=" * 40)
            
            sample = "I am loving the new AI tools! They are running amazingly well."
            
            print(f"\n📝 Input: {sample}")
            print("\n🔧 Step-by-Step Processing:\n")
            
            # Step 1: Clean
            cleaned = preprocessor.clean_text(sample)
            print(f"Step 1 (Clean): {cleaned}")
            
            # Step 2: Tokenize
            tokens = preprocessor.custom_tokenize(cleaned)
            print(f"Step 2 (Tokenize): {tokens}")
            
            # Step 3: Remove stopwords
            tokens_no_stop = preprocessor.remove_stopwords(tokens)
            print(f"Step 3 (Remove stopwords): {tokens_no_stop}")
            
            # Step 4: Lemmatize
            lemmatized = preprocessor.lemmatize_tokens(tokens_no_stop)
            print(f"Step 4 (Lemmatize): {lemmatized}")
            
            # Final output
            final = ' '.join(lemmatized)
            print(f"\n✅ FINAL OUTPUT: {final}")
        
        # ============================================
        # OPTION 6: Exit
        # ============================================
        elif choice == '6':
            print("\n👋 Thank you for using Text Preprocessing Pipeline!")
            print("✅ Task 2 Complete!")
            break
        
        else:
            print("❌ Invalid choice! Please enter 1-6")

if __name__ == "__main__":
    main()