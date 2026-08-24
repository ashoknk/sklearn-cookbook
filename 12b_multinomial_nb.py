"""
===============================================================================
Text Classification Framework: Spam Detection with Multinomial Naive Bayes
===============================================================================
This script demonstrates an end-to-end NLP classification pipeline:
1. Text Vectorization: Converting raw text documents into term-frequency 
   count matrices using CountVectorizer.
2. Naive Bayes Modeling: Training a MultinomialNB classifier designed for 
   discrete word count features.
3. Test Inference: Vectorizing unseen test messages using the fitted vocabulary 
   and predicting binary categories ('spam' vs. 'not spam').

MultinomialNB: A classifier designed for data with discrete features like word counts.
===============================================================================
"""

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# 1. Sample training data and labels
X_train = [
    "Free money now",
    "Hi Bob, let's meet tomorrow",
    "Win a prize and cash",
    "Meeting agenda for project review",
]
y_train = ["spam", "not spam", "spam", "not spam"]

# 2. Convert text to word count vectors
vectorizer = CountVectorizer()
X_train_counts = vectorizer.fit_transform(X_train)

# 3. Train the Multinomial Naive Bayes model
model = MultinomialNB()
model.fit(X_train_counts, y_train)

# 4. Test with a new message
X_test = ["Win cash now", "Let's meet tomorrow"]
X_test_counts = vectorizer.transform(X_test)

predictions = model.predict(X_test_counts)
print(predictions)  # Output: ['spam', 'not spam']
