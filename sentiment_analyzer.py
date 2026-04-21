"""
Sentiment Analysis Project
==========================
A simple machine learning project that classifies text as positive or negative
using Logistic Regression and TF-IDF features.

Author: Reem Mahdi
GitHub: https://github.com/reemmahdi
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib


# ---------------------------------------------------------
# 1. Sample dataset (you can replace this with a larger CSV)
# ---------------------------------------------------------
data = {
    "text": [
        # Positive examples
        "I love this product, it works amazingly well",
        "Absolutely fantastic experience, highly recommend",
        "Best purchase I have ever made, so happy",
        "The quality is excellent and the price is fair",
        "Wonderful service, I am very satisfied",
        "Amazing exceeded all my expectations",
        "Really enjoyed using it, great value",
        "Super happy with my purchase, five stars",
        "Love it so much, perfect in every way",
        "Great product, works perfectly as described",
        "Excellent quality and fast shipping",
        "Very pleased with this purchase",
        "Outstanding performance, highly satisfied",
        "Beautiful design and amazing functionality",
        "Perfect, exactly what I was looking for",
        "Wonderful experience, will buy again",
        # Negative examples
        "I hate this, it broke after one day",
        "Terrible product, complete waste of money",
        "Very disappointed, would not buy again",
        "Awful quality, I want a refund immediately",
        "Worst experience ever, stay away from this",
        "Horrible customer service and poor design",
        "Not worth the money, very bad",
        "Disgusting, I regret buying it",
        "Broke immediately, total garbage",
        "Poor quality, do not recommend at all",
        "Complete waste, terrible experience",
        "Very bad product, extremely disappointed",
        "Awful design and horrible performance",
        "Useless, returning it right away",
        "Worst purchase ever, totally regret it",
        "Bad quality and terrible service",
    ],
    "label": [1] * 16 + [0] * 16,
    # 1 = Positive, 0 = Negative
}

df = pd.DataFrame(data)


# ---------------------------------------------------------
# 2. Split the data
# ---------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.25, random_state=42
)


# ---------------------------------------------------------
# 3. Convert text to numeric features (TF-IDF)
# ---------------------------------------------------------
vectorizer = TfidfVectorizer(lowercase=True, stop_words="english")
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)


# ---------------------------------------------------------
# 4. Train the model
# ---------------------------------------------------------
model = LogisticRegression()
model.fit(X_train_vec, y_train)


# ---------------------------------------------------------
# 5. Evaluate the model
# ---------------------------------------------------------
y_pred = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)

print("=" * 50)
print(f"Model Accuracy: {accuracy * 100:.2f}%")
print("=" * 50)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Negative", "Positive"]))


# ---------------------------------------------------------
# 6. Save the trained model and vectorizer
# ---------------------------------------------------------
joblib.dump(model, "sentiment_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")
print("\n✅ Model and vectorizer saved successfully!")


# ---------------------------------------------------------
# 7. Prediction function for new sentences
# ---------------------------------------------------------
def predict_sentiment(text: str) -> str:
    """Predict sentiment of a given text."""
    vec = vectorizer.transform([text])
    prediction = model.predict(vec)[0]
    probability = model.predict_proba(vec)[0].max()
    sentiment = "Positive 😊" if prediction == 1 else "Negative 😞"
    return f"{sentiment} (confidence: {probability * 100:.1f}%)"


# ---------------------------------------------------------
# 8. Test with new examples
# ---------------------------------------------------------
if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("Testing with new sentences:")
    print("=" * 50)

    test_sentences = [
        "I really love this, it's amazing!",
        "This is the worst thing I have ever bought.",
        "Pretty good quality and fast delivery.",
        "Complete garbage, do not recommend.",
    ]

    for sentence in test_sentences:
        result = predict_sentiment(sentence)
        print(f"\nText: {sentence}")
        print(f"Result: {result}")
