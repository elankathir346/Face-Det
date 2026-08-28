import os
import sys
import time

import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Paths are resolved relative to this file, so the script works no matter
# which directory you launch it from.
HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# STEP 1: Face Detection - OpenCV's pre-trained Haar Cascade Classifier
# ---------------------------------------------------------------------------
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
if face_cascade.empty():
    raise RuntimeError(f"Failed to load the Haar cascade from '{CASCADE_PATH}'.")

# ---------------------------------------------------------------------------
# STEP 2: Emotion Detection Model - CNN trained on FER2013
# ---------------------------------------------------------------------------
MODEL_PATH = os.path.join(HERE, "fer2013_mini_XCEPTION.102-0.66.hdf5")
EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Could not find '{MODEL_PATH}'.\n"
        "Download it with:\n"
        "  curl -L -o fer2013_mini_XCEPTION.102-0.66.hdf5 "
        "https://github.com/oarriaga/face_classification/raw/master/"
        "trained_models/emotion_models/fer2013_mini_XCEPTION.102-0.66.hdf5"
    )

emotion_model = load_model(MODEL_PATH, compile=False)

# input_shape is (batch, height, width, channels); cv2.resize wants (width, height).
_, IN_H, IN_W, _ = emotion_model.input_shape
MODEL_INPUT_SIZE = (IN_W, IN_H)  # e.g. (64, 64)


def predict_emotions(face_rois):
    """Run a list of grayscale face crops through the model in a single batch.

    Returns a list of (label, confidence) pairs, one per input crop.
    """
    if not face_rois:
        return []

    batch = np.stack([cv2.resize(roi, MODEL_INPUT_SIZE) for roi in face_rois])
    batch = batch.astype("float32") / 255.0
    batch = np.expand_dims(batch, axis=-1)  # channel dimension

    # Calling the model directly is much faster than .predict() for the small,
    # one-frame-at-a-time batches a webcam loop produces. The input is wrapped
    # in a list to match the model's single named input, which keeps Keras 3
    # from warning about the input structure on every call.
    preds = np.asarray(emotion_model([batch], training=False))

    results = []
    for row in preds:
        results.append((EMOTIONS[int(np.argmax(row))], float(np.max(row)) * 100))
    return results


# ---------------------------------------------------------------------------
# STEP 3: Combine Face Detection with Emotion Recognition
# ---------------------------------------------------------------------------
def process_frame(frame, box_color=(0, 255, 0)):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
    )

    boxes, rois = [], []
    for (x, y, w, h) in faces:
        roi = gray[y:y + h, x:x + w]
        if roi.size == 0:
            continue
        boxes.append((x, y, w, h))
        rois.append(roi)

    for (x, y, w, h), (label, confidence) in zip(boxes, predict_emotions(rois)):
        cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)
        text = f"{label} ({confidence:.0f}%)"
        cv2.putText(
            frame, text, (x, max(y - 10, 0)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, box_color, 2
        )

    return frame, len(boxes)


def open_camera(index=0):
    """Open a webcam, preferring DirectShow on Windows (it opens far faster)."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            return cap
        cap.release()
    raise RuntimeError("Could not open webcam. Check your camera connection/permissions.")


# ---------------------------------------------------------------------------
# STEP 4: Interactive User Interface (keyboard controls)
#   q -> quit
#   p -> pause / resume the video feed
#   s -> save a snapshot of the current frame
#   c -> cycle the bounding-box color
# ---------------------------------------------------------------------------
WINDOW = "Face & Emotion Detector"


def main():
    cap = open_camera(0)

    colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (0, 255, 255)]
    color_index = 0
    running = True
    frame = None
    num_faces = 0

    print("Controls:  [q] quit   [p] pause/resume   [s] save snapshot   [c] change box color")

    try:
        while True:
            if running:
                ret, new_frame = cap.read()
                if not ret:
                    print("Failed to read from webcam.")
                    break
                frame, num_faces = process_frame(new_frame, colors[color_index])

            if frame is not None:
                # Draw the status onto a copy so the text does not pile up on
                # the same frame while paused.
                display = frame.copy()
                status = f"Faces detected: {num_faces}" + ("" if running else "  [PAUSED]")
                cv2.putText(display, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (255, 255, 255), 2)
                cv2.imshow(WINDOW, display)

                # Stop if the user closed the window with the X button.
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("p"):
                running = not running
                print("Paused" if not running else "Resumed")
            elif key == ord("s") and frame is not None:
                filename = os.path.join(HERE, f"snapshot_{time.strftime('%Y%m%d_%H%M%S')}.png")
                cv2.imwrite(filename, frame)
                print(f"Saved {filename}")
            elif key == ord("c"):
                color_index = (color_index + 1) % len(colors)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
