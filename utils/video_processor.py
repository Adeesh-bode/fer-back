# utils/video_processor.py -- dont remove this comment

import cv2
from .emotion_detector import EmotionDetector

def analyze_video(video_path, detector: EmotionDetector):
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()

    preds = detector.predict_emotions(frames)
    summary = detector.summarize_emotions(preds)
    return summary
