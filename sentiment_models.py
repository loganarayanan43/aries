import os
import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

# NOTE: This module includes simple training on tiny demo dataset the first time it's used,
# so the API will return reasonable outputs without requiring you to train models yourself.
# For production, replace demo training with real labelled datasets.

DEMO_SENTIMENT_DATA = [
    ("I love this product, it's amazing!", "positive"),
    ("This is the best thing I've bought.", "positive"),
    ("Absolutely fantastic experience.", "positive"),
    ("I am very happy with the service.", "positive"),
    ("I hate this, it's terrible.", "negative"),
    ("Worst purchase ever.", "negative"),
    ("Very disappointing and bad.", "negative"),
    ("Not good at all.", "negative"),
    ("It's okay, not great.", "neutral"),
    ("Average quality, nothing special.", "neutral"),
]

DEMO_EMOTION_DATA = [
    ("I am so happy and excited!", "joy"),
    ("I feel very sad today.", "sadness"),
    ("I am furious and angry about this.", "anger"),
    ("This scares me a lot.", "fear"),
    ("Wow, that's surprising!", "surprise"),
    ("That made me feel disgusted.", "disgust"),
    ("I don't feel anything in particular.", "neutral"),
]

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

class BaseTextClassifier:
    def __init__(self, model_type='logistic_regression', model_name='base'):
        self.model_type = model_type
        self.model_name = model_name
        self.pipeline = None
        os.makedirs(MODEL_DIR, exist_ok=True)
        self._ensure_model()

    def _model_path(self):
        return os.path.join(MODEL_DIR, f"{self.model_name}_{self.model_type}.joblib")

    def set_model_type(self, model_type):
        if model_type != self.model_type:
            self.model_type = model_type
            self._ensure_model()

    def _choose_estimator(self):
        if self.model_type in ('logistic_regression', 'logreg'):
            return LogisticRegression(max_iter=1000)
        if self.model_type in ('random_forest', 'rf'):
            return RandomForestClassifier(n_estimators=200)
        if self.model_type in ('naive_bayes', 'nb'):
            return MultinomialNB()
        if self.model_type in ('svm', 'linear_svc'):
            return LinearSVC()
        # default
        return LogisticRegression(max_iter=1000)

    def _ensure_model(self):
        path = self._model_path()
        if os.path.exists(path):
            try:
                self.pipeline = joblib.load(path)
                return
            except Exception:
                self.pipeline = None

        # If model not found, create and train on demo data
        estimator = self._choose_estimator()
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1,2))),
            ('clf', estimator)
        ])
        texts, labels = self._get_demo_data()
        self.pipeline.fit(texts, labels)
        joblib.dump(self.pipeline, path)

    def predict(self, texts):
        if self.pipeline is None:
            self._ensure_model()
        preds = self.pipeline.predict(texts)
        return preds.tolist()

    def _get_demo_data(self):
        return [], []

class SentimentClassifier(BaseTextClassifier):
    def __init__(self, model_type='logistic_regression'):
        super().__init__(model_type=model_type, model_name='sentiment')

    def _get_demo_data(self):
        texts = [t for t, l in DEMO_SENTIMENT_DATA]
        labels = [l for t, l in DEMO_SENTIMENT_DATA]
        return texts, labels

class EmotionClassifier(BaseTextClassifier):
    def __init__(self, model_type='random_forest'):
        super().__init__(model_type=model_type, model_name='emotion')

    def _get_demo_data(self):
        texts = [t for t, l in DEMO_EMOTION_DATA]
        labels = [l for t, l in DEMO_EMOTION_DATA]
        return texts, labels
