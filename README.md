# sentiment_aries_web

Sentiment Analysis & Emotion Detection Project

A comprehensive sentiment analysis and emotion detection system with advanced text preprocessing, multiple machine learning models, and a simple web interface.

## Features
- Text cleaning, tokenization, lemmatization
- TF-IDF vectorization
- Classic ML models: Logistic Regression, Random Forest, Naive Bayes, SVM
- Emotion detection (7 classes)
- Flask web UI with API endpoints

## Quick start
1. Create virtual environment:
   ```
   python -m venv venv
   source venv/bin/activate   # or venv\Scripts\activate on Windows
   ```

2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

3. Download NLTK data:
   ```
   python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"
   ```

4. Run the app:
   ```
   python app.py
   ```

Open http://localhost:5000
