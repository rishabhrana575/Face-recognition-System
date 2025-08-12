import cv2
import numpy as np
import time
from pathlib import Path

# Load the pre-trained model for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Function to capture images and generate labels
def capture_images(path):
    # Open the webcam
    cap = cv2.VideoCapture(0)
    
    # Create the dataset directory if it doesn't exist
    Path(path).mkdir(parents=True, exist_ok=True)

    # Initialize parameters
    count = 0  # Image counter for each subject

    while count < 100:
        # Capture frame-by-frame
        ret, frame = cap.read()
        if not ret:
            break

        # Convert frame to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(100, 100))

        # Draw a rectangle around the faces
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

            # Save the captured face in the dataset directory
            cv2.imwrite(f"{path}/{count}.jpg", gray[y:y+h, x:x+w])
            count += 1

            # Break the loop if 100 images are captured
            if count >= 100:
                break

        # Display the resulting frame
        cv2.imshow('Capture Face', frame)

        # Press 'q' to exit the video capturing loop
        if cv2.waitKey(1) & 0xFF == ord('q') or count >= 100:
            break

    # When everything is done, release the capture
    cap.release()
    cv2.destroyAllWindows()

# Path to the dataset
path = 'dataset'

# Capture images for training
capture_images(path)

# Function to get the images and label data
def get_images_and_labels(path):
    image_paths = [p for p in Path(path).rglob("*.jpg")]
    images = []
    labels = []
    for image_path in image_paths:
        # Read the image and convert to grayscale
        image = cv2.imread(str(image_path))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)
        
        # Append to images and labels
        for (x, y, w, h) in faces:
            images.append(gray[y:y+h, x:x+w])
            labels.append(1)  # Single subject, so label is always 1
    return images, labels

# Get the images and labels
images, labels = get_images_and_labels(path)

# Create the LBPH face recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()

# Train the recognizer
recognizer.train(images, np.array(labels))

# Save the model
trainer_path = Path(path) / 'trainer.yml'
recognizer.save(str(trainer_path))

print("Training Complete!")
