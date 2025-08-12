import cv2
import numpy as np
from pathlib import Path

# Load the pre-trained model for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Path to the directory containing trainer.yml
path = 'dataset/trainer.yml'

# Check if the trainer.yml file exists
if not Path(path).is_file():
    print("Error: trainer.yml file not found. Run trainer.py to train the model first.")
    exit()

# Load the pre-trained model for face recognition
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(str(path))

# Open the webcam
cap = cv2.VideoCapture(0)

while True:
    # Capture frame-by-frame
    ret, frame = cap.read()
    if not ret:
        break

    # Convert frame to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(30, 30))

    # Recognize faces
    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        id_, confidence = recognizer.predict(roi_gray)
        
        # Display confidence level and label
        if confidence < 100:
            subject = "Subject"
            confidence = "  {0}%".format(round(100 - confidence))
        else:
            subject = "Unmatched"
            confidence = "  {0}%".format(round(120 - confidence))

        # Put text on the screen
        cv2.putText(frame, f"Person: {subject}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(frame, f"Confidence: {confidence}", (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 1, cv2.LINE_AA)

        # Draw a rectangle around the face
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    # Display the resulting frame
    cv2.imshow('Face Recognition', frame)

    # Check for quit key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the webcam and close all OpenCV windows
cap.release()
cv2.destroyAllWindows()
