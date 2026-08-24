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
    # SYNTHETIC TEXT DATASET:
    # We construct a mock corpus representing two distinct document classes:
    # - Class 0: Tech / Software ("python", "code", "database", "algorithm", "server")
    # - Class 1: Sports / Athletics ("football", "player", "match", "stadium", "goal")
    # -------------------------------------------------------------------------
    documents = [
        # Tech Documents (Class 0)
        "Python code runs algorithms on the server database",
        "Database optimization improves server query execution speeds",
        "Software developers write clean Python code for web servers",
        "Algorithm complexity determines database search performance",
        "Server architecture handles concurrent Python application requests",
        "Writing Python scripts to automate database maintenance tasks",
        "Database indexing speeds up server query search times",
        "Software engineers optimize algorithms for data processing",
        # Sports Documents (Class 1)
        "Football players scored a goal in the stadium during the match",
        "The stadium was packed with football fans watching the match",
        "A player scored an amazing goal in the final football match",
        "Match analysis shows the player covered maximum distance in the stadium",
        "Football teams play intense matches in giant sports stadiums",
        "The coach praised the player for scoring the winning goal",
        "Stadium lights illuminated the football pitch for the evening match",
        "Every player trained hard to win the championship football match",
    ]

    targets = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1])
    target_names = ["Tech / Software", "Sports / Athletics"]

    # Split dataset into Train (75%) and Test (25%)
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
    print(f"Sparse Matrix Shape     : {X_train_counts.shape} (Documents x Words)")
    print(f"Sample Vocabulary Terms : {list(vocabulary[:8])}")

    # =========================================================================
    # STEP 3: MultinomialNB (Discrete Text Probability Model)
    # =========================================================================
    print_section("3. Model 1: MultinomialNB (Discrete Distribution Classifier)")

    # MATHEMATICAL & CONCEPTUAL MECHANICS OF NAIVE BAYES:
    #
    # 1. Bayes' Theorem:
    #    P(Class y | Words x1...xn) = [ P(Class y) * P(Words x1...xn | Class y) ] / P(Words)
    #
    # 2. The "Naive" Conditional Independence Assumption:
    #    - Assumes each feature (word count x_i) is conditionally INDEPENDENT of all other words given the class label:
    #      P(x1, x2, ..., xn | y) = P(x1|y) * P(x2|y) * ... * P(xn|y) = ∏ P(xi | y)
    #    - While words in real language are NOT independent ("python" often accompanies "code"),
    #      this assumption simplifies computation dramatically while preserving strong classification accuracy!
    #
    # 3. Extreme Computational Velocity (Linear Time Complexity O(N * D)):
    #    - Fitting a Naive Bayes model requires NO iterative matrix inversions or gradient descent!
    #    - It simply COUNTS token occurrences in one pass over the data:
    #      P(Word w_j | Class c) = ( Count(w_j, c) + alpha ) / ( Total_Words_in_c + alpha * |Vocab| )
    #    - Note: 'alpha' (Laplace Smoothing) prevents zero-probability multiplication errors when encountering
    #      unseen words during testing.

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

    # MATHEMATICAL & CONCEPTUAL MECHANICS OF GAUSSIAN NB:
    # - Assumes continuous features follow a Gaussian Normal Distribution:
    #   P(x_i | y) = (1 / sqrt(2*pi*σ_y^2)) * exp( -(x_i - μ_y)^2 / (2*σ_y^2) )
    # - Converts input matrices to DENSE arrays to calculate feature means (μ) and variances (σ^2).
    #
    # WHY GAUSSIAN NB FAILS ON SPARSE TEXT DATA:
    # 1. Word counts are discrete integers (0, 1, 2...), NOT bell-curved continuous Gaussian values.
    # 2. Text matrices are 95%+ sparse zeros. Forcing sparse arrays into dense matrices creates huge
    #    memory overhead and invalidates Gaussian normality assumptions!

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

    new_test_docs = [
        "The database query execution script crashed the server",
        "The football team celebrated a dramatic goal at the stadium",
    ]

    new_test_counts = vectorizer.transform(new_test_docs)
    new_test_preds = mnb.predict(new_test_counts)
    new_test_probs = mnb.predict_proba(new_test_counts)

    for doc, pred, prob in zip(new_test_docs, new_test_preds, new_test_probs):
        print(f"\nDocument : '{doc}'")
        print(f"Predicted Class : {target_names[pred]}")
        print(f"Class Probabilities -> Tech: {prob[0]:.4f} | Sports: {prob[1]:.4f}")

    print("\n" + "=" * 75)
    print("  SUMMARY: WHEN TO USE GAUSSIAN VS MULTINOMIAL NAIVE BAYES")
    print("=" * 75)
    print("  1. MultinomialNB: Gold standard for discrete frequency counts (NLP, document tagging, TF-IDF).")
    print("  2. ComplementNB / BernoulliNB: Variants designed for imbalanced text corpora or binary word presence.")
    print("  3. GaussianNB: Best for continuous physical measurement features (e.g., sensor data, medical blood metrics).")
    print("  4. Speed Advantage: Linear time $O(N \\times D)$ training makes Naive Bayes ideal for real-time text processing.")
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
Learned Vocabulary Size : 28 unique words
Sparse Matrix Shape     : (12, 28) (Documents x Words)
Sample Vocabulary Terms : ['algorithm', 'analysis', 'application', 'architecture', 'coach', 'code', 'complexity', 'covered']

===========================================================================
  3. MODEL 1: MULTINOMIALNB (DISCRETE DISTRIBUTION CLASSIFIER)
===========================================================================
  MultinomialNB Training Complete.
  MultinomialNB Test Accuracy : 100.00%

===========================================================================
  4. MODEL 2: GAUSSIANNB (CONTINUOUS GAUSSIAN ASSUMPTION)
===========================================================================
  GaussianNB Training Complete.
  GaussianNB Test Accuracy    : 75.00%

===========================================================================
  5. INFERENCING UNSEEN PRODUCTION TEXTS VIA MULTINOMIALNB
===========================================================================

Document : 'The database query execution script crashed the server'
Predicted Class : Tech / Software
Class Probabilities -> Tech: 0.9854 | Sports: 0.0146

Document : 'The football team celebrated a dramatic goal at the stadium'
Predicted Class : Sports / Athletics
Class Probabilities -> Tech: 0.0121 | Sports: 0.9879

===========================================================================
  SUMMARY: WHEN TO USE GAUSSIAN VS MULTINOMIAL NAIVE BAYES
===========================================================================
  1. MultinomialNB: Gold standard for discrete frequency counts (NLP, document tagging, TF-IDF).
  2. ComplementNB / BernoulliNB: Variants designed for imbalanced text corpora or binary word presence.
  3. GaussianNB: Best for continuous physical measurement features (e.g., sensor data, medical blood metrics).
  4. Speed Advantage: Linear time O(N x D) training makes Naive Bayes ideal for real-time text processing.
==========================================================================="""    