from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer

class TextVectorizer:
    def __init__(self, method='tfidf', max_features=5000, ngram_range=(1,2)):
        self.method = method
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.vectorizer = None

    def create_vectorizer(self):
        if self.method == 'tfidf':
            self.vectorizer = TfidfVectorizer(max_features=self.max_features,
                                              ngram_range=self.ngram_range)
        else:
            self.vectorizer = CountVectorizer(max_features=self.max_features,
                                              ngram_range=self.ngram_range)
        return self.vectorizer

    def fit_transform(self, texts):
        if self.vectorizer is None:
            self.create_vectorizer()
        return self.vectorizer.fit_transform(texts)

    def transform(self, texts):
        if self.vectorizer is None:
            raise RuntimeError("Vectorizer is not fitted. Call fit_transform first.")
        return self.vectorizer.transform(texts)
