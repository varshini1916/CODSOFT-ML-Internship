import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

data = pd.read_csv("spam.csv", encoding="latin-1")

data = data.iloc[:, :2]
data.columns = ["label", "message"]

data["label"] = data["label"].map({"ham":0, "spam":1})

X_train, X_test, y_train, y_test = train_test_split(
    data["message"], data["label"], test_size=0.25
)

vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = MultinomialNB()
model.fit(X_train_vec, y_train)

pred = model.predict(X_test_vec)

print("Accuracy:", accuracy_score(y_test, pred))
for i in range(10):
    print("Message:", X_test.iloc[i])
    print("Predicted:", "Spam" if pred[i] == 1 else "Ham")
    print("Actual:", "Spam" if y_test.iloc[i] == 1 else "Ham")
    print("------")