import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

# Load dataset
df = pd.read_csv("tickets.csv")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    df['ticket_description'],
    df['priority'],
    test_size=0.2,
    random_state=42
)

# Convert text → TF-IDF features
vectorizer = TfidfVectorizer(stop_words='english')
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Train ML model
model = LogisticRegression()
model.fit(X_train_tfidf, y_train)

# Evaluate
pred = model.predict(X_test_tfidf)
print("Accuracy:", accuracy_score(y_test, pred))
print("\nClassification Report:\n", classification_report(y_test, pred))

# Test with your own ticket
sample = ["System crash when trying to deploy code"]
sample_tfidf = vectorizer.transform(sample)
print("\nPredicted Priority:", model.predict(sample_tfidf)[0])
