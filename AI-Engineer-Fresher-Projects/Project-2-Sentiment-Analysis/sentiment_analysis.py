# Sentiment Analysis Project

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
from wordcloud import WordCloud

# Load dataset
df = pd.read_csv("dataset.csv")
print("Dataset preview:")
print(df.head())

# Features & Target
X = df["Text"]          # ✅ matches your CSV
y = df["Sentiment"]     # ✅ matches your CSV

# Convert text to numerical features (Bag of Words)
vectorizer = CountVectorizer()
X_vectorized = vectorizer.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_vectorized, y, test_size=0.25, random_state=42)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 🔹 Sentiment Distribution Plot
sns.countplot(x="Sentiment", data=df, palette="coolwarm")
plt.title("Sentiment Distribution")
plt.savefig("sentiment_distribution.png")
plt.show()

# 🔹 Word Cloud for Positive & Negative Sentences
text_pos = " ".join(df[df["Sentiment"] == "positive"]["Text"])
text_neg = " ".join(df[df["Sentiment"] == "negative"]["Text"])

wc_pos = WordCloud(width=400, height=200, background_color="white", colormap="Greens").generate(text_pos)
wc_neg = WordCloud(width=400, height=200, background_color="white", colormap="Reds").generate(text_neg)

wc_pos.to_file("positive_wordcloud.png")
wc_neg.to_file("negative_wordcloud.png")

print("✅ Sentiment distribution & word clouds saved as images.")
