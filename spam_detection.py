import pandas as pd
import string
import nltk
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords

try:
    df = pd.read_csv(
        "spam.csv",
        encoding="latin-1",
        sep='\t',                  
        names=["label", "message"], 
        usecols=[0, 1],
        on_bad_lines='skip',
        engine='python'
    )

    df['label'] = df['label'].astype(str).str.strip().str.lower()

    print("✅ Dataset loaded successfully!")
    print(df.head())
    print("\n📊 Label distribution:")
    print(df['label'].value_counts())

except Exception as e:
    print("❌ Error loading dataset:", e)
    exit()

df = df.dropna(subset=['message'])

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = "".join([c for c in text if c not in string.punctuation])
    words = text.split()
    return " ".join(words)

df['clean_message'] = df['message'].apply(clean_text)

X = df['clean_message']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

vectorizer = TfidfVectorizer(stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = MultinomialNB()
model.fit(X_train_vec, y_train)

y_pred = model.predict(X_test_vec)

print("\n📊 Model Evaluation:")
print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

def predict_message(message):
    cleaned = clean_text(message)
    vectorized = vectorizer.transform([cleaned])

    if vectorized.nnz == 0:
        print("⚠️ No known words found in message. Unable to classify reliably.")
        return "unknown"

    proba = model.predict_proba(vectorized)[0]
    proba_dict = dict(zip(model.classes_, proba))

    ham_prob = proba_dict.get('ham', 0) * 100
    spam_prob = proba_dict.get('spam', 0) * 100

    print(f"📊 Ham Probability: {ham_prob:.2f}% | Spam Probability: {spam_prob:.2f}%")

    if spam_prob >= 50:
        return "spam"
    elif spam_prob < 50:
        return "ham"

print("\n📩 Example Predictions:")
print("Message: 'Congratulations! You won a prize' →", predict_message("Congratulations! You won a prize"))
print("Message: 'Hey, are we meeting today?' →", predict_message("Hey, are we meeting today?"))

while True:
    user_input = input("\n📧 Enter a message or mail (or type 'exit' to quit): ")
    if user_input.lower().strip() == 'exit':
        print("👋 Exiting Spam Detector.")
        break

    result = predict_message(user_input)
    if result == 'spam':
        print("🚨 This message is SPAM.")
    elif result == 'ham':
        print("✅ This message is NOT SPAM.")
    else:
        print("❓ Unable to classify this message.")
