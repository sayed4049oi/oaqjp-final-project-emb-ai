# Final project: Emotion Detection with Watson NLP

This repository contains a Flask application that detects anger, disgust, fear,
joy, and sadness in text. It uses the Watson NLP `emotion_workflow` when the
Watson NLP runtime is installed and includes a small local fallback so the
application and tests can run in a basic Python environment.

## Run the application

Install the requirements and start the Flask development server:

```bash
python3 -m pip install -r requirements.txt
python3 server.py
```

Open <http://127.0.0.1:5000>, enter text, and select **Analyze emotion**.
The JSON endpoint is `/emotionDetector?textToAnalyze=...`.

## Test

```bash
python3 -m unittest -v
```