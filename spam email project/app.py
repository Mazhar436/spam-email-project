import streamlit as st
import pandas as pd
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
from wordcloud import WordCloud
import matplotlib.pyplot as plt


st.set_page_config(page_title="Spam Email Detector", page_icon="📧")
st.title("📧 Advanced Spam Email Detection App")
st.write("Enter an email message to check if it is Spam or Ham. You can also see model stats and word clouds!")


# Load Dataset

@st.cache_data
def load_data():
    df = pd.read_csv("spam.csv", encoding="latin-1")
    df = df[['v1','v2']]
    df.columns = ['label','message']
    df['label'] = df['label'].map({'ham':0, 'spam':1})
    return df

df = load_data()

# Text Cleaning

def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

df['message'] = df['message'].apply(clean_text)


# Train Model

X = df['message']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = MultinomialNB()
model.fit(X_train_vec, y_train)


# Model Accuracy

y_pred = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)
st.sidebar.subheader("Model Performance")
st.sidebar.write(f" Accuracy: {accuracy*100:.2f}%")


# Word Clouds

st.sidebar.subheader("Word Clouds")
spam_words = ' '.join(df[df['label']==1]['message'])
ham_words = ' '.join(df[df['label']==0]['message'])

if st.sidebar.checkbox("Show Spam WordCloud"):
    wc_spam = WordCloud(width=400, height=250, background_color='white').generate(spam_words)
    plt.figure(figsize=(8,5))
    plt.imshow(wc_spam, interpolation='bilinear')
    plt.axis('off')
    st.sidebar.pyplot(plt)

if st.sidebar.checkbox("Show Ham WordCloud"):
    wc_ham = WordCloud(width=400, height=250, background_color='white').generate(ham_words)
    plt.figure(figsize=(8,5))
    plt.imshow(wc_ham, interpolation='bilinear')
    plt.axis('off')
    st.sidebar.pyplot(plt)

# User Input

st.subheader("Check Your Email")
user_input = st.text_area("✉ Enter Email Text Here")

if st.button("Check Email"):
    if user_input.strip() != "":
        cleaned = clean_text(user_input)
        vector_input = vectorizer.transform([cleaned])
        prediction = model.predict(vector_input)
        probability = model.predict_proba(vector_input)[0][1]  # Probability of spam

        if prediction[0] == 1:
            st.error(f"🚨 This is SPAM Email! (Confidence: {probability*100:.2f}%)")
        else:
            st.success(f"✅ This is HAM (Normal Email) (Spam Probability: {probability*100:.2f}%)")
    else:
        st.warning("Please enter some text")