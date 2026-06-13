import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

data = pd.read_csv("reviews.csv")

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(data["review"])

y = data["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

prediction = model.predict(X_test)

print("Predictions:")
print(prediction)

accuracy = accuracy_score(y_test, prediction)

print("Accuracy:", accuracy)

review = [input("Enter a review: ")]

review_vector = vectorizer.transform(review)

result = model.predict(review_vector)

print("Sentiment:", result[0])