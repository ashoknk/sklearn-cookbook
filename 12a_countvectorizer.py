"""
===============================================================================
Natural Language Processing: Text Vectorization with CountVectorizer
===============================================================================
This script demonstrates Bag-of-Words (BoW) text processing using CountVectorizer:
1. Basic Word Tokenization: Converting raw text into a frequency matrix of unique words.
2. Stop Words Filtering: Automatically removing common English words (e.g., 'is', 'and').
3. N-grams (Bigrams): Capturing multi-word sequence context (2-word pairs).
4. Combining Filters: Applying stop words removal and bigram extraction together.

CountVectorizer: Turns text into numbers by counting how often each word appears
https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.CountVectorizer.html
===============================================================================
"""
from sklearn.feature_extraction.text import CountVectorizer

def main():
    # 1. Define a simple text corpus (list of documents)
    corpus = [
        "Hello world",
        "Python is great and python is easy",
        "Hello python",
    ]

    print("=" * 70)
    print("  1. STANDARD COUNT VECTORIZER (UNIGRAMS / SINGLE WORDS)")
    print("=" * 70)
    # Extracts all individual unique words (unigrams) and counts their frequencies
    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(corpus)

    print("Vocabulary:", vectorizer.get_feature_names_out())
    print("Count Matrix:\n", X.toarray())
    

    print("\n" + "=" * 70)
    print("  2. STOP WORDS REMOVAL (FILTERING COMMON WORDS)")
    print("=" * 70)
    # Removes common English stop words (like 'is', 'and') to keep meaningful terms
    vectorizer_sw = CountVectorizer(stop_words="english")
    X_sw = vectorizer_sw.fit_transform(corpus)

    print("Vocabulary (Filtered):", vectorizer_sw.get_feature_names_out())
    print("Count Matrix:\n", X_sw.toarray())

    

    print("\n" + "=" * 70)
    print("  3. N-GRAMS ONLY (BIGRAMS / 2-WORD PAIRS)")
    print("=" * 70)
    # Captures adjacent 2-word pairs (ngram_range=(2,2)) to preserve word sequence context
    vectorizer_ng = CountVectorizer(ngram_range=(2, 2))
    X_ng = vectorizer_ng.fit_transform(corpus)

    print("Vocabulary (Bigrams):", vectorizer_ng.get_feature_names_out())
    print("Count Matrix:\n", X_ng.toarray())
    

    print("\n" + "=" * 70)
    print("  4. COMBINED: STOP WORDS + BIGRAMS")
    print("=" * 70)
    # Removes stop words FIRST, then creates 2-word pairs from the remaining words
    vectorizer_swng = CountVectorizer(stop_words="english", ngram_range=(2, 2))
    X_swng = vectorizer_swng.fit_transform(corpus)

    print("Vocabulary (Filtered Bigrams):", vectorizer_swng.get_feature_names_out())
    print("Count Matrix:\n", X_swng.toarray())


if __name__ == "__main__":
    main()


"""
The get_feature_names_out() method returns the vocabulary (unique words) that 
CountVectorizer automatically learned from your text data. 
Let me show you what it does and how you can control it.

1. Control Vocabulary Size:

vectorizer = CountVectorizer(
    stop_words="english",
    max_features=50,        # Limit to top 50 most frequent words
    min_df=2,              # Word must appear in at least 2 documents
    max_df=0.8             # Ignore words in more than 80% of docs
)
2. Control Word Processing:

vectorizer = CountVectorizer(
    lowercase=False,        # Keep original case
    stop_words=None,       # Include all words (no stop word removal)
    ngram_range=(1, 2),    # Include single words AND word pairs
    token_pattern=r'\b[a-zA-Z]{3,}\b'  # Only words 3+ letters
)
3. Provide Your Own Vocabulary:

custom_vocab = ['python', 'database', 'football', 'goal', 'server', 'player']
vectorizer = CountVectorizer(vocabulary=custom_vocab)"""    