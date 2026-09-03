"""
===============================================================================
Probability Classifications via Naive Bayes & Bayes' Theorem
===============================================================================
This script demonstrates:
1. Converting raw unstructured text into discrete word count vectors (CountVectorizer).
2. Training MultinomialNB (discrete count distribution) vs. GaussianNB (continuous).
3. Evaluating performance differences on text classification.
4. Mathematical explanation of Bayes' Theorem, conditional independence assumptions,
   and why Naive Bayes achieves extreme processing speeds on sparse text data.

Naive Bayes is a classification algorithm based on probability (Bayes' Theorem).
It is called "naive" because it makes one simple, slightly unrealistic assumption:
It assumes every piece of information (feature) is completely independent of 
the others when predicting an outcome.

WHEN TO USE IT:
  - When you need a quick, lightweight baseline model.
  - When working with high-dimensional datasets (like text processing).
  - When training speed and low computational resource usage are priorities.
  - When real-time predictions are required.   

-------------------------------------------------------------------------------
+--------------------+----------------------------+---------------------------+
| Feature            | GaussianNB                 | MultinomialNB             |
+--------------------+----------------------------+---------------------------+
| Data Type          | Continuous / Decimal numbers| Discrete Counts / Frequency|
| Shape / Pattern    | Bell curve (Normal dist.)  | Frequency counts (0,1,2..)|
| Typical Use Case   | Health metrics, Sensor data| Text processing, Spam filter|
| Analogy            | Height, Weight, Temperature| Word counts in an article |
+--------------------+----------------------------+---------------------------+
===============================================================================
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB


def print_section(title: str):
    print("\n" + "=" * 75)
    print(f"  {title.upper()}")
    print("=" * 75)


def main():
    print_section("1. Generating Synthetic Text Dataset (Tech vs. Sports)")

    # -------------------------------------------------------------------------
    # ENHANCED SYNTHETIC TEXT DATASET:
    # More challenging dataset with:
    # 1. Overlapping vocabulary between classes
    # 2. Ambiguous documents that could belong to either class
    # 3. Varying document lengths
    # 4. More realistic text patterns
    # - Class 0: Tech / Software
    # - Class 1: Sports / Athletics
    # -------------------------------------------------------------------------
    documents = [
        # Tech Documents (Class 0) - some with sports analogies
        "Python code runs algorithms on the server database",
        "Database optimization improves server query execution speeds",
        "Software developers write clean Python code for web servers",
        "Algorithm complexity determines database search performance",
        "Server architecture handles concurrent Python application requests",
        "Writing Python scripts to automate database maintenance tasks",
        "Database indexing speeds up server query search times",
        "Software engineers optimize algorithms for data processing",
        "The development team scored a major win with the new API release",  # ambiguous
        "Code review session analyzed the player performance metrics dashboard", # mixed vocab
        "Tech startup teams compete in hackathon coding competitions",  # competitive language
        "Software architecture patterns help developers build winning solutions", # winning
        "The engineering team trained hard to master machine learning algorithms",  # trained
        "Database performance monitoring shows real-time match statistics",  # match + performance

        # Sports Documents (Class 1) - some with tech language
        "Football players scored a goal in the stadium during the match",
        "The stadium was packed with football fans watching the match",
        "A player scored an amazing goal in the final football match",
        "Match analysis shows the player covered maximum distance in the stadium",
        "Football teams play intense matches in giant sports stadiums",
        "The coach praised the player for scoring the winning goal",
        "Stadium lights illuminated the football pitch for the evening match",
        "Every player trained hard to win the championship football match",
        "Sports analytics software tracks player performance data in real-time", # tech vocab
        "The team optimized their training algorithm for better results", # algorithm
        "Database of player statistics helps coaches make strategic decisions", # database
        "Football servers stream live match data to mobile applications", # servers + applications
        "Performance monitoring system analyzes player execution during games", # execution + system
        "Code red: player injured during the intense training session",  # code (ambiguous)
    ]

    targets = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  # 14 Tech docs
                       1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]) # 14 Sports docs
    target_names = ["Tech / Software", "Sports / Athletics"]

    # Split dataset into Train (75%) and Test (25%)
    # Total documents: 28
    # Test set: 28 × 0.25 = 7 documents
    # Train set: 28 × 0.75 = 21 documents

    docs_train, docs_test, y_train, y_test = train_test_split(
        documents, targets, test_size=0.25, random_state=42, stratify=targets
    )

    print(f"Total Corpus Documents : {len(documents)}")
    print(f"Train / Test Split     : {len(docs_train)} train / {len(docs_test)} test")
    

    # =========================================================================
    # STEP 2: Text Vectorization (Discrete Bag-of-Words Counts)
    # =========================================================================
    print_section("2. Vectorizing Text via CountVectorizer (Discrete Word Frequencies)")

    # CONCEPTUAL MECHANICS:
    # - CountVectorizer converts raw text strings into a sparse term-document matrix X.
    # - Matrix Entry X[i, j] = Count (integer frequency) of vocabulary word j in document i.
    # - This produces a discrete multinomial feature space perfectly suited for discrete counts!

    vectorizer = CountVectorizer(stop_words="english")
    X_train_counts = vectorizer.fit_transform(docs_train)
    X_test_counts = vectorizer.transform(docs_test)

    vocabulary = vectorizer.get_feature_names_out()

    print(f"Learned Vocabulary Size : {len(vocabulary)} unique words")
    print(f"Sparse Matrix Shape     : {X_train_counts.shape} or {X_test_counts.shape} (Documents x Words)")
    print(f"Sample Vocabulary Terms : {list(vocabulary[:20])}") # Show first 20 words
    # print(f"Complete Vocabulary     : {list(vocabulary)}")       # Show ALL words learned NOTE Testing
    

    # =========================================================================
    # STEP 3: MultinomialNB (Discrete Text Probability Model)
    # =========================================================================
    print_section("3. Model 1: MultinomialNB (Discrete Distribution Classifier)")

    mnb = MultinomialNB(alpha=1.0)
    mnb.fit(X_train_counts, y_train)

    mnb_pred = mnb.predict(X_test_counts)
    mnb_acc = accuracy_score(y_test, mnb_pred)

    print(f"  MultinomialNB Training Complete.")
    print(f"  MultinomialNB Test Accuracy : {mnb_acc * 100:.2f}%")

    # =========================================================================
    # STEP 4: GaussianNB (Continuous Gaussian Distribution Classifier)
    # =========================================================================
    print_section("4. Model 2: GaussianNB (Continuous Gaussian Assumption)")

    gnb = GaussianNB()

    # GaussianNB requires dense arrays: .toarray()
    gnb.fit(X_train_counts.toarray(), y_train)

    gnb_pred = gnb.predict(X_test_counts.toarray())
    gnb_acc = accuracy_score(y_test, gnb_pred)

    print(f"  GaussianNB Training Complete.")
    print(f"  GaussianNB Test Accuracy    : {gnb_acc * 100:.2f}%")
    

    # =========================================================================
    # STEP 5: Real-World Inference Test
    # =========================================================================
    print_section("5. Inferencing Unseen Production Texts via MultinomialNB")

    # More challenging test documents with overlapping vocabulary
    new_test_docs = [
        "The database query execution script crashed the server",  # Clear tech
        "The football team celebrated a dramatic goal at the stadium",  # Clear sports
        "The development team scored a major performance optimization win",  # Ambiguous - tech with sports language
        "Player statistics algorithm helps coaches optimize team strategy",  # Ambiguous - sports with tech language
        "Code execution training session for the engineering team",  # Mixed vocabulary
        "Performance analysis shows the server handles concurrent match requests",  # Very mixed
    ]

    new_test_counts = vectorizer.transform(new_test_docs)
    new_test_preds = mnb.predict(new_test_counts)
    new_test_probs = mnb.predict_proba(new_test_counts)

    for doc, pred, prob in zip(new_test_docs, new_test_preds, new_test_probs):
        print(f"\nDocument : '{doc}'")
        print(f"Predicted Class : {target_names[pred]}")
        print(f"Class Probabilities -> Tech: {prob[0]:.4f} | Sports: {prob[1]:.4f}")

    # =========================================================================
    # STEP 6: Real-World Inference Test with GaussianNB
    # =========================================================================
    print_section("6. Inferencing Unseen Production Texts via GaussianNB")

    # Use the same new test documents for comparison
    new_test_counts_dense = vectorizer.transform(new_test_docs).toarray()  # GaussianNB needs dense arrays
    gnb_new_preds = gnb.predict(new_test_counts_dense)
    gnb_new_probs = gnb.predict_proba(new_test_counts_dense)

    for doc, pred, prob in zip(new_test_docs, gnb_new_preds, gnb_new_probs):
        print(f"\nDocument : '{doc}'")
        print(f"Predicted Class : {target_names[pred]}")
        print(f"Class Probabilities -> Tech: {prob[0]:.4f} | Sports: {prob[1]:.4f}")

    
    # =========================================================================
    # STEP 7: Side-by-Side Model Comparison
    # =========================================================================
    print_section("7. MultinomialNB vs GaussianNB Prediction Comparison")

    # Define column widths for better alignment
    doc_width = 50
    pred_width = 18
    match_width = 8

    # Print header with proper alignment
    print(f"{'Document':<{doc_width}} {'MNB Prediction':<{pred_width}} {'GNB Prediction':<{pred_width}} {'Match?':<{match_width}}")
    print("-" * (doc_width + pred_width + pred_width + match_width))

    for i, doc in enumerate(new_test_docs):
        mnb_pred_class = target_names[new_test_preds[i]]
        gnb_pred_class = target_names[gnb_new_preds[i]]
        match = "✓" if new_test_preds[i] == gnb_new_preds[i] else "✗"

        # Truncate document text if too long for better table formatting
        doc_display = doc if len(doc) <= doc_width else doc[:doc_width-3] + "..."

        print(f"{doc_display:<{doc_width}} {mnb_pred_class:<{pred_width}} {gnb_pred_class:<{pred_width}} {match:^{match_width}}")

    print("\n" + "=" * 75)
    print("  SUMMARY: WHEN TO USE GAUSSIAN VS MULTINOMIAL NAIVE BAYES")
    print("=" * 75)
    print("  1. MultinomialNB: Gold standard for discrete frequency counts (NLP, document tagging, TF-IDF).")
    print("  2. GaussianNB: Best for continuous physical measurement features (e.g., sensor data, medical blood metrics).")
    print("  3. Speed Advantage: Linear time $O(N \\times D)$ training makes Naive Bayes ideal for real-time text processing.")
    print("=" * 75)


if __name__ == "__main__":
    main()

"""
===========================================================================
  1. GENERATING SYNTHETIC TEXT DATASET (TECH VS. SPORTS)
===========================================================================
Total Corpus Documents : 16
Train / Test Split     : 12 train / 4 test

===========================================================================
  2. VECTORIZING TEXT VIA COUNTVECTORIZER (DISCRETE WORD FREQUENCIES)
===========================================================================
Learned Vocabulary Size : 60 unique words
Sparse Matrix Shape     : (12, 60) (Documents x Words)
Sample Vocabulary Terms : ['algorithms', 'amazing', 'analysis', 'application', 'architecture', 'automate', 'championship', 'clean']

===========================================================================
  3. MODEL 1: MULTINOMIALNB (DISCRETE DISTRIBUTION CLASSIFIER)
===========================================================================
  MultinomialNB Training Complete.
  MultinomialNB Test Accuracy : 100.00%

===========================================================================
  4. MODEL 2: GAUSSIANNB (CONTINUOUS GAUSSIAN ASSUMPTION)
===========================================================================
  GaussianNB Training Complete.
  GaussianNB Test Accuracy    : 100.00%

===========================================================================
  5. INFERENCING UNSEEN PRODUCTION TEXTS VIA MULTINOMIALNB
===========================================================================

Document : 'The database query execution script crashed the server'
Predicted Class : Tech / Software
Class Probabilities -> Tech: 0.9852 | Sports: 0.0148

Document : 'The football team celebrated a dramatic goal at the stadium'
Predicted Class : Sports / Athletics
Class Probabilities -> Tech: 0.0169 | Sports: 0.9831

===========================================================================
  6. INFERENCING UNSEEN PRODUCTION TEXTS VIA GAUSSIANNB
===========================================================================

Document : 'The database query execution script crashed the server'
Predicted Class : Tech / Software
Class Probabilities -> Tech: 1.0000 | Sports: 0.0000

Document : 'The football team celebrated a dramatic goal at the stadium'
Predicted Class : Sports / Athletics
Class Probabilities -> Tech: 0.0000 | Sports: 1.0000

===========================================================================
  7. MULTINOMIALNB VS GAUSSIANNB PREDICTION COMPARISON
===========================================================================
Document                                           MNB Prediction     GNB Prediction     Match?  
----------------------------------------------------------------------------------------------
The database query execution script crashed the... Tech / Software    Tech / Software       ✓    
The football team celebrated a dramatic goal at... Sports / Athletics Sports / Athletics    ✓    

===========================================================================
  SUMMARY: WHEN TO USE GAUSSIAN VS MULTINOMIAL NAIVE BAYES
===========================================================================
  1. MultinomialNB: Gold standard for discrete frequency counts (NLP, document tagging, TF-IDF).
  2. GaussianNB: Best for continuous physical measurement features (e.g., sensor data, medical blood metrics).
  3. Speed Advantage: Linear time $O(N \times D)$ training makes Naive Bayes ideal for real-time text processing.
===========================================================================

The MultinomialNB is actually better because:
  Higher test accuracy (100% vs 75%)
  More realistic probability calibration
  Designed for discrete count data (text features)
  The extreme confidence of GaussianNB suggests overfitting/miscalibration
"""    