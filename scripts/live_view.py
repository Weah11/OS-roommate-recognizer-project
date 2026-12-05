import os
import time
import cv2
import numpy as np
from dotenv import load_dotenv
from roommate_recognizer.recognition.engine import FaceEngine
from roommate_recognizer.sources.rtsp import open_rtsp

TRACK_EVERY = 2
RECHECK_UNKNOWN_SECONDS = 0.5
RECHECK_NAMED_SECONDS = 2.0
FORGET_AFTER_SECONDS = 5.0

load_dotenv()
gallery = np.load("data/enrolled/gallery.npz")
engine = FaceEngine()
capture = open_rtsp(os.environ["RTSP_URL"])

frame_number = 0
detections = []
people = {}
milliseconds = 0

cv2.namedWindow("Live recognition", cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
cv2.resizeWindow("Live recognition", 1280, 720)

while True:
    ok, frame = capture.read()
    if not ok:
        print("Frame read failed")
        break

    if frame_number % TRACK_EVERY == 0:
        start = time.perf_counter()
        now = time.time()
        result = engine.person_detector.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[0],
            conf=0.5,
            device=engine.device,
            verbose=False,
        )[0]

        detections = []
        if result.boxes.id is not None:
            boxes = result.boxes.xyxy.tolist()
            track_ids = result.boxes.id.int().tolist()

            for box, track_id in zip(boxes, track_ids):
                x1, y1, x2, y2 = [int(value) for value in box]
                person = people.setdefault(track_id, {"name": "unknown", "score": 0.0, "last_check": 0.0})
                person["last_seen"] = now

                wait = RECHECK_UNKNOWN_SECONDS if person["name"] == "unknown" else RECHECK_NAMED_SECONDS
                if now - person["last_check"] >= wait:
                    person["last_check"] = now
                    crop = frame[max(y1, 0):y2, max(x1, 0):x2]
                    if crop.size:
                        faces = engine.embed_faces(crop)
                        if faces:
                            name, score = engine.identify(faces[0], gallery["names"], gallery["embeddings"])
                            if name != "unknown" and score >= person["score"]:
                                person["name"] = name
                                person["score"] = score

                label = f"#{track_id} {person['name']}"
                if person["name"] != "unknown":
                    label += f" {person['score']:.2f}"
                detections.append((x1, y1, x2, y2, label))

        for track_id in list(people):
            if now - people[track_id]["last_seen"] > FORGET_AFTER_SECONDS:
                del people[track_id]

        milliseconds = (time.perf_counter() - start) * 1000

    for x1, y1, x2, y2, label in detections:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, label, (x1, max(y1 - 10, 25)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.putText(frame, f"{milliseconds:.0f} ms", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    cv2.imshow("Live recognition", frame)
    frame_number += 1

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

capture.release()
cv2.destroyAllWindows()