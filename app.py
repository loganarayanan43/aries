from flask import Flask, request, jsonify, render_template
from data_preprocessing import TextPreprocessor
from sentiment_models import SentimentClassifier, EmotionClassifier

app = Flask(__name__)

preprocessor = TextPreprocessor()

# For quick demo, we'll create classifiers lazily (first call will train simple demo models if not present).
sentiment_clf = SentimentClassifier()  # default: logistic regression
emotion_clf = EmotionClassifier()      # default: random forest

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/api/sentiment', methods=['POST'])
def analyze_sentiment():
    data = request.get_json(force=True)
    text = data.get('text', '')
    model_type = data.get('model_type', None)
    cleaned = preprocessor.preprocess_text(text)
    if model_type:
        sentiment_clf.set_model_type(model_type)
    pred = sentiment_clf.predict([cleaned])[0]
    return jsonify({"sentiment": pred})

@app.route('/api/emotion', methods=['POST'])
def analyze_emotion():
    data = request.get_json(force=True)
    text = data.get('text', '')
    model_type = data.get('model_type', None)
    cleaned = preprocessor.preprocess_text(text)
    if model_type:
        emotion_clf.set_model_type(model_type)
    pred = emotion_clf.predict([cleaned])[0]
    return jsonify({"emotion": pred})

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({"status": "healthy"})

if __name__ == "__main__":
    app.run(debug=True)
