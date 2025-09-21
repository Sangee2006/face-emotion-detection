
import torch
import cv2
import imutils

# 🔧 Patch torch.load so it always loads model on CPU
torch_load = torch.load
def load_cpu(path, *args, **kwargs):
    return torch_load(path, map_location=torch.device('cpu'))
torch.load = load_cpu

from facial_emotion_recognition import EmotionRecognition

# Initialize emotion recognition on CPU
er = EmotionRecognition(device='cpu')

# Open laptop/USB webcam
cap = cv2.VideoCapture(0)   # 0 = default camera

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Detect emotions
    frame = er.recognise_emotion(frame, return_type='BGR')

    # Resize for display
    frame = imutils.resize(frame, width=450)

    # Show frame
    cv2.imshow("Emotion Recognition (Webcam)", frame)

    # Exit on ESC key
    key = cv2.waitKey(1) & 0xFF
    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()
