import os
import re
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from nltk.tokenize import word_tokenize
from gensim.models import Word2Vec

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, SpatialDropout1D
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping

CSV_PATH = 'dataset/GMaps_Review_Classified.csv'
MODEL_DIR = 'saved_models'
os.makedirs(MODEL_DIR, exist_ok=True)

MAX_WORDS = 5000
MAX_LEN = 50
EMBED_DIM = 128
EPOCHS = 20
BATCH_SIZE = 32
TEST_SPLIT = 0.2
RANDOM_STATE = 42

W2V_WINDOW = 5
W2V_MIN_COUNT = 2
W2V_WORKERS = 4
W2V_EPOCHS = 30

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

print("=" * 60)
print("  TRAINING LSTM + Word2Vec")
print("  Analisis Sentimen & Emosi")
print("  Wisata Pacitan, Jawa Timur")
print("=" * 60)

print("\n[1] Loading dataset...")
df = pd.read_csv(CSV_PATH, on_bad_lines='skip')
print(f"    Total samples : {len(df)}")
print(f"    Columns       : {list(df.columns)}")
print(f"\n    Label distribution:")
for label, count in df['labels'].value_counts().items():
    print(f"      {label:8s} : {count}")

print("\n[2] Text cleaning & tokenization...")
df['Review_Clean'] = df['Review'].apply(clean_text)
df['Tokens'] = df['Review_Clean'].apply(word_tokenize)

print("[3] Training Word2Vec...")
all_tokens = df['Tokens'].tolist()
w2v_model = Word2Vec(
    sentences=all_tokens,
    vector_size=EMBED_DIM,
    window=W2V_WINDOW,
    min_count=W2V_MIN_COUNT,
    workers=W2V_WORKERS,
    epochs=W2V_EPOCHS,
    sg=1
)
print(f"    Vocabulary size : {len(w2v_model.wv)}")

print("[4] Building embedding matrix...")
word_index = {word: idx + 1 for idx, word in enumerate(w2v_model.wv.index_to_key)}
vocab_size = min(MAX_WORDS, len(word_index) + 1)

embedding_matrix = np.zeros((vocab_size, EMBED_DIM))
for word, idx in word_index.items():
    if idx >= vocab_size:
        break
    if word in w2v_model.wv:
        embedding_matrix[idx] = w2v_model.wv[word]
    else:
        embedding_matrix[idx] = np.random.uniform(-0.05, 0.05, EMBED_DIM)

print(f"    Vocabulary size (capped) : {vocab_size}")
print(f"    Embedding matrix shape   : {embedding_matrix.shape}")

print("[5] Encoding labels...")
le = LabelEncoder()
y = le.fit_transform(df['labels'])
num_classes = len(le.classes_)
print(f"    Classes ({num_classes}): {list(le.classes_)}")

print("[6] Sequences & padding...")
sequences = [[word_index.get(w, 0) for w in tokens] for tokens in all_tokens]
X = pad_sequences(sequences, maxlen=MAX_LEN, padding='post', truncating='post')
y_cat = to_categorical(y, num_classes)
print(f"    X shape   : {X.shape}")
print(f"    y shape   : {y_cat.shape}")

print("\n[7] Train / Test split...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y_cat, test_size=TEST_SPLIT, random_state=RANDOM_STATE, stratify=y
)
print(f"    Train : {X_train.shape[0]} samples")
print(f"    Test  : {X_test.shape[0]} samples")

print("\n[8] Building LSTM model with Word2Vec embeddings...")
model = Sequential([
    Embedding(
        input_dim=vocab_size,
        output_dim=EMBED_DIM,
        weights=[embedding_matrix],
        trainable=True,
        input_length=MAX_LEN
    ),
    SpatialDropout1D(0.2),
    LSTM(128, dropout=0.2, recurrent_dropout=0.2),
    Dense(num_classes, activation='softmax')
])

model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

model.summary()

early_stop = EarlyStopping(
    monitor='val_loss', patience=3, restore_best_weights=True, verbose=1
)

print(f"\n[9] Training model (max {EPOCHS} epochs)...")
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stop],
    verbose=1
)

print("\n[10] Evaluating on test set...")
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"    Test accuracy : {test_acc:.4f}")
print(f"    Test loss     : {test_loss:.4f}")

print("\n[11] Saving model & artifacts...")
model_path = os.path.join(MODEL_DIR, 'lstm_emotion_model.h5')
model.save(model_path)
print(f"    Model    : {model_path}")

w2v_path = os.path.join(MODEL_DIR, 'word2vec.model')
w2v_model.save(w2v_path)
print(f"    Word2Vec : {w2v_path}")

artifacts = {
    'word_index': word_index,
    'label_encoder': le,
    'max_len': MAX_LEN,
    'vocab_size': vocab_size,
    'embed_dim': EMBED_DIM,
}
artifacts_path = os.path.join(MODEL_DIR, 'artifacts.pkl')
with open(artifacts_path, 'wb') as f:
    pickle.dump(artifacts, f)
print(f"    Artifacts: {artifacts_path}")

print("\n[12] Plotting training history...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(history.history['accuracy'], label='Train', marker='o')
ax1.plot(history.history['val_accuracy'], label='Validation', marker='o')
ax1.set_title('Model Accuracy')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Accuracy')
ax1.legend()
ax1.grid(True, linestyle='--', alpha=0.6)

ax2.plot(history.history['loss'], label='Train', marker='o')
ax2.plot(history.history['val_loss'], label='Validation', marker='o')
ax2.set_title('Model Loss')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss')
ax2.legend()
ax2.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plot_path = os.path.join(MODEL_DIR, 'training_history.png')
fig.savefig(plot_path, dpi=150)
plt.show()

print("\n" + "=" * 60)
print("  TRAINING SELESAI")
print("=" * 60)
print(f"\n  Akurasi pengujian: {test_acc:.2%}")
print(f"  Word2Vec vocab   : {len(w2v_model.wv)} words")
print(f"  Model siap digunakan oleh Flask di saved_models/")
print("=" * 60)
