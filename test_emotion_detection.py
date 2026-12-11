"""Unit tests for emotion detection and invalid input handling."""

import unittest
from unittest.mock import patch

import emotion_detection
from EmotionDetection import emotion_detector


class EmotionDetectorTests(unittest.TestCase):
    def test_dominant_emotions(self):
        samples = {
            "I am so happy I am doing this": "joy",
            "I hate working long hours": "anger",
            "I feel disgusted by this": "disgust",
            "I am so sad about this": "sadness",
            "I am afraid of what might happen": "fear",
        }
        for text, expected in samples.items():
            with self.subTest(expected=expected):
                self.assertEqual(
                    emotion_detector(text)["dominant_emotion"], expected
                )

    def test_blank_input_returns_none_scores(self):
        result = emotion_detector("   ")
        self.assertTrue(all(result[key] is None for key in (
            "anger", "disgust", "fear", "joy", "sadness", "dominant_emotion"
        )))

    def test_watson_bad_request_returns_none_scores(self):
        with patch.object(emotion_detection, "emotion_model", lambda _text: {
            "status_code": 400
        }):
            result = emotion_detection.emotion_detector("invalid")
        self.assertTrue(all(value is None for value in result.values()))

    def test_watson_scores_are_formatted_and_dominant_selected(self):
        response = {
            "emotionPredictions": [{
                "emotion": {
                    "anger": 0.1,
                    "disgust": 0.2,
                    "fear": 0.3,
                    "joy": 0.9,
                    "sadness": 0.4,
                }
            }]
        }
        with patch.object(emotion_detection, "emotion_model", lambda _text: response):
            result = emotion_detection.emotion_detector("sample")
        self.assertEqual(result["dominant_emotion"], "joy")
        self.assertEqual(result["joy"], 0.9)


if __name__ == "__main__":
    unittest.main()
