from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from preprocessing import prepare_data


# ==========================================
# 1. LOAD PREPROCESSED DATA
# ==========================================

data = prepare_data()


# ==========================================
# 2. GET TEXT AND LABELS
# ==========================================

X = data["clean_content"]

y = data["label"]


# ==========================================
# 3. CREATE TF-IDF VECTORIZER
# ==========================================

vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)


# ==========================================
# 4. CONVERT TEXT INTO NUMBERS
# ==========================================

X_tfidf = vectorizer.fit_transform(X)


# ==========================================
# 5. SPLIT DATA INTO TRAINING AND TESTING
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ==========================================
# 6. DISPLAY INFORMATION
# ==========================================

print("=" * 60)
print("TF-IDF FEATURE ENGINEERING SUCCESSFUL")
print("=" * 60)

print("\nTotal Articles:", X_tfidf.shape[0])

print("Total Features:", X_tfidf.shape[1])

print("\nTraining Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape:")
print(X_test.shape)

print("\nTraining Labels:")
print(y_train.shape)

print("\nTesting Labels:")
print(y_test.shape)