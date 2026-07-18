import csv

import pandas as pd
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,
)



# --- Counting ---

# Load SMS data
df = pd.read_csv(
    "data/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"],
    quoting=csv.QUOTE_NONE,
)

# Spam/Ham counts
counts = df["label"].value_counts()
print(f"Spam/Ham counts:\n{counts}\n")

# Spam/Ham proportions
print(f"Spam/Ham proportions:\n{df['label'].value_counts(normalize=True).round(3)}\n")



# --- Preprocessing ---

# Load spaCy
nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

# One spaCy pass
def clean(doc):
    return [tok.lemma_.lower() for tok in doc if tok.is_alpha and not tok.is_stop]

df["tokens"] = [clean(doc) for doc in nlp.pipe(df["message"], batch_size=64)]

# Checking
print(f"Tokens:\n{df['tokens'].head(3)}\n")



# --- Encoding ---

# Join tokens into one string
df["text"] = df["tokens"].str.join(" ")

# Checking
print(f"Text:\n{df['text'].head(3)}\n")

# TF-IDF vectorizer
vectorizer = TfidfVectorizer(sublinear_tf=True, min_df=2, ngram_range=(1, 2))



# --- Split ---

# 80/20, stratified, shuffled
X_train, X_test, y_train, y_test = train_test_split(
    df["text"],
    df["label"],
    test_size=0.2,
    stratify=df["label"],
    random_state=6,
)

# Checking
print(f"Training set size: {len(X_train)}")
print(f"Test set size: {len(X_test)}")
print(f"\nTraining set proportions:\n{y_train.value_counts(normalize=True).round(3)}")
print(f"\nTest set proportions:\n{y_test.value_counts(normalize=True).round(3)}")



# --- Train ---

# Fit TF-IDF on the training text only
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Fit model and print scores
def train_and_score(model, X, y, name):
    model.fit(X, y)
    pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, pred)
    prec = precision_score(y_test, pred, pos_label="spam")
    rec = recall_score(y_test, pred, pos_label="spam")
    f1 = f1_score(y_test, pred, pos_label="spam")
    print(f"\n{name}:")
    print(f"  Accuracy:  {acc:.3f}")
    print(f"  Precision: {prec:.3f}")
    print(f"  Recall:    {rec:.3f}")
    print(f"  F1 Score:  {f1:.3f}")
    return model

# Small dataset
n = 500
Xs, ys = X_train_vec[:n], y_train[:n]
print(f"\n--- Small dataset ({n} messages) ---")
train_and_score(MultinomialNB(), Xs, ys, "Naive Bayes")
train_and_score(LogisticRegression(max_iter=1000), Xs, ys, "Logistic Regression")

# Full dataset
print(f"\n--- Full dataset ---")
nb = train_and_score(MultinomialNB(), X_train_vec, y_train, "Naive Bayes")
logreg = train_and_score(LogisticRegression(max_iter=1000), X_train_vec, y_train, "Logistic Regression")



# --- Test ---

# Test metrics for one model
def scores(model):
    pred = model.predict(X_test_vec)
    return {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, pos_label="spam"),
        "recall": recall_score(y_test, pred, pos_label="spam"),
        "f1": f1_score(y_test, pred, pos_label="spam"),
    }

# Model comparison
table = pd.DataFrame(
    {"Naive Bayes": scores(nb), "Logistic Regression": scores(logreg)}
).round(3)
print(f"\nComparison Table (Full Dataset):\n{table}")

# Confusion matrix
labels = ["ham", "spam"]
for name, model in [("Naive Bayes", nb), ("Logistic Regression", logreg)]:
    cm = confusion_matrix(y_test, model.predict(X_test_vec), labels=labels)
    print(f"\n{name} Confusion Matrix:")
    print(pd.DataFrame(cm, index=labels, columns=labels))



# --- Predict ---

# Best model
def spam_f1(model):
    return f1_score(y_test, model.predict(X_test_vec), pos_label="spam")

best_name, best_model = max(
    [("Naive Bayes", nb), ("Logistic Regression", logreg)],
    key=lambda m: spam_f1(m[1]),
)
print(f"\nBest model: {best_name}")

# Predict new messages
def classify(message):
    tokens = clean(nlp(message))
    vec = vectorizer.transform([" ".join(tokens)])
    return best_model.predict(vec)[0]

# Test with new messages
print("\n--- Testing New Messages ---")
for message in [
    "URGENT! You have won a 1 week FREE membership. Call 09061701461 to claim now.",
    "Hey, are we still on for lunch tomorrow at 1?",
]:
    print(f"\nInput: \"{message}\"")
    print(f"Model output: {classify(message)}")
