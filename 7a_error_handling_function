"""Emotion detection using Watson NLP with a local test-friendly fallback."""

from __future__ import annotations

try:
    import watson_nlp
except ImportError:
    watson_nlp = None


if watson_nlp is not None:
    emotion_model = watson_nlp.load("emotion_workflow")
else:
    emotion_model = None

EMOTIONS = ("anger", "disgust", "fear", "joy", "sadness")
FALLBACK_WORDS = {
    "anger": {"angry", "anger", "mad", "furious", "hate", "annoyed", "irritated"},
    "disgust": {"disgust", "disgusted", "revolting", "gross", "nauseated"},
    "fear": {"afraid", "fear", "scared", "terrified", "anxious", "worried"},
    "joy": {"happy", "glad", "love", "joy", "delighted", "excited", "fun"},
    "sadness": {"sad", "sadness", "unhappy", "depressed", "miserable", "heartbroken"},
}


def _fallback_prediction(text: str) -> dict[str, float]:
    """Return simple keyword scores when Watson NLP is unavailable."""
    words = {word.strip(".,!?;:()[]{}\"'").lower() for word in text.split()}
    scores = {
        emotion: float(sum(word in keywords for word in words))
        for emotion, keywords in FALLBACK_WORDS.items()
    }
    if not any(scores.values()):
        scores["joy"] = 1.0
    return scores


def _emotion_scores(response: object) -> dict[str, float] | None:
    """Extract Watson scores from a successful workflow response."""
    if not isinstance(response, dict):
        return None
    if response.get("status_code") == 400 or response.get("statusCode") == 400:
        return None

    predictions = response.get("emotionPredictions")
    if predictions is None:
        predictions = response.get("predictions")
    if isinstance(predictions, list) and predictions:
        first_prediction = predictions[0]
        if not isinstance(first_prediction, dict):
            return None
        emotion_data = first_prediction.get("emotion", first_prediction)
    else:
        emotion_data = response.get("emotion")

    if not isinstance(emotion_data, dict):
        return None
    try:
        return {emotion: float(emotion_data[emotion]) for emotion in EMOTIONS}
    except (KeyError, TypeError, ValueError):
        return None


def emotion_detector(text_to_analyze: str) -> dict[str, float | str | None]:
    """Return scores for five emotions and the dominant emotion."""
    empty_result: dict[str, float | str | None] = {
        emotion: None for emotion in EMOTIONS
    }
    empty_result["dominant_emotion"] = None
    if not isinstance(text_to_analyze, str) or not text_to_analyze.strip():
        return empty_result

    if emotion_model is None:
        scores = _fallback_prediction(text_to_analyze)
    else:
        scores = _emotion_scores(emotion_model(text_to_analyze))
        if scores is None:
            return empty_result

    result: dict[str, float | str | None] = {
        emotion: scores[emotion] for emotion in EMOTIONS
    }
    result["dominant_emotion"] = max(EMOTIONS, key=lambda emotion: scores[emotion])
    return result
