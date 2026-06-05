import os
import pickle
import numpy as np

from nltk.tokenize import word_tokenize

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

class EmotionPredictor:
    def __init__(self, model_path=None, w2v_path=None, artifacts_path=None):
        if model_path is None:
            model_path = os.path.join(BASE_DIR, 'saved_models', 'lstm_w2v_model.h5')
        if w2v_path is None:
            w2v_path = os.path.join(BASE_DIR, 'saved_models', 'word2vec.model')
        if artifacts_path is None:
            artifacts_path = os.path.join(BASE_DIR, 'saved_models', 'artifacts.pkl')

        self.model_path = os.path.abspath(model_path)
        self.w2v_path = os.path.abspath(w2v_path)
        self.artifacts_path = os.path.abspath(artifacts_path)

        self._model = None
        self._word_index = None
        self._label_encoder = None
        self._max_len = None
        self._model_ok = True
        self._reason = ''

        for fpath, label in [
            (self.model_path, 'Model'),
            (self.w2v_path, 'Word2Vec'),
            (self.artifacts_path, 'Artifacts'),
        ]:
            if not os.path.isfile(fpath):
                self._model_ok = False
                self._reason += f'File {label} tidak ditemukan di:\n  {fpath}\n'

    def _load(self):
        if self._model is not None:
            return
        if not self._model_ok:
            raise RuntimeError(self._reason)

        from tensorflow.keras.preprocessing.sequence import pad_sequences
        from tensorflow.keras.models import load_model

        self._pad_sequences = pad_sequences
        self._model = load_model(self.model_path)

        self._vocab_size = self._model.layers[0].input_dim

        with open(self.artifacts_path, 'rb') as f:
            artifacts = pickle.load(f)

        self._word_index = artifacts['word_index']
        self._label_encoder = artifacts['label_encoder']
        self._max_len = artifacts.get('max_len', 50)

    def predict(self, text, return_tokens=False):
        self._load()
        tokens = word_tokenize(text.lower())
        seq = [self._word_index.get(w, 0) for w in tokens]
        seq = [i if i < self._vocab_size else 0 for i in seq]
        padded = self._pad_sequences([seq], maxlen=self._max_len, padding='post')
        probs = self._model.predict(padded, verbose=0)[0]
        label_idx = int(np.argmax(probs))

        classes = list(self._label_encoder.classes_)
        label = self._label_encoder.inverse_transform([label_idx])[0]
        probabilities = {c: float(p) for c, p in zip(classes, probs)}

        result = {
            'label': label,
            'confidence': float(probs[label_idx]),
            'probabilities': probabilities
        }

        if return_tokens:
            known = [w for w in tokens if w in self._word_index]
            unknown = [w for w in tokens if w not in self._word_index]
            result['tokens'] = {
                'all': tokens,
                'known': known,
                'unknown': unknown,
                'known_count': len(known),
                'unknown_count': len(unknown),
                'vocab_used': len(set(tokens) & set(self._word_index.keys()))
            }

        return result

    def predict_with_tokens(self, text):
        return self.predict(text, return_tokens=True)

    def predict_batch(self, texts):
        self._load()
        return [self.predict(t) for t in texts]
