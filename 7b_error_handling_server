"""Flask web application for the emotion detection project."""

from flask import Flask, jsonify, render_template, request

from emotion_detection import emotion_detector

app = Flask(__name__)


@app.get("/")
def index():
    """Render the emotion detection interface."""
    return render_template("index.html")


@app.get("/emotionDetector")
def detect_emotion():
    """Analyze the provided text and return its emotion scores."""
    text_to_analyze = request.args.get("textToAnalyze", "")
    result = emotion_detector(text_to_analyze)
    if result["dominant_emotion"] is None:
        return jsonify({"error": "Invalid text! Please try again!"}), 400
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
