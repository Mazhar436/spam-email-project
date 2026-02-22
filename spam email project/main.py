import pandas as pd
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# 1. Load Dataset

df = pd.read_csv("spam.csv", encoding="latin-1")

# Keep only useful columns
df = df[['v1','v2']]
df.columns = ['label','message']

# Convert label to numbers
df['label'] = df['label'].map({'ham':0, 'spam':1})

print("Dataset Loaded Successfully ✅")
print(df.head())

# ==============================
# 2. Text Cleaning Function
# ==============================

def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

df['message'] = df['message'].apply(clean_text)

# 3. Split Data


X = df['message']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Convert Text to Numbers (TF-IDF)

vectorizer = TfidfVectorizer()
X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

# 5. Train Model (Naive Bayes)

model = MultinomialNB()
model.fit(X_train, y_train)

print("Model Trained Successfully ")

# 6. Test Model

y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# 7. Custom Email Prediction

while True:
    user_input = input("\nEnter email text (or type exit): ")

    if user_input.lower() == "exit":
        break

    cleaned = clean_text(user_input)
    vector_input = vectorizer.transform([cleaned])
    prediction = model.predict(vector_input)

    if prediction[0] == 1:
        print(" This is SPAM email")
    else:
        print(" This is HAM (Normal email)")