import csv
import time
import numpy as np
from roommate_recognizer.recognition.engine import FaceEngine


def run_recognition(buffer, stop, dropped, csv_path, delay_ms):
    engine = FaceEngine()
    gallery = np.load("data/enrolled/gallery.npz")
    names, embeddings = gallery["names"], gallery["embeddings"]

    with open(csv_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["frame_id", "capture_time", "finish_time", "latency_ms", "result", "dropped_so_far"])
        try:
            while not stop.is_set():
                frame = buffer.get()
                if frame is None:
                    continue
                if delay_ms:
                    time.sleep(delay_ms / 1000)
                results = []
                for face in engine.embed_people(frame.image):
                    name, score = engine.identify(face, names, embeddings)
                    results.append(f"{name}:{score:.2f}")
                finish = time.time()
                latency = (finish - frame.capture_time) * 1000
                result = "|".join(results) or "no_face"
                writer.writerow([frame.frame_id, frame.capture_time, finish, f"{latency:.1f}", result, dropped.value])
                file.flush()
                print(f"frame={frame.frame_id} latency={latency:.0f}ms dropped={dropped.value} {result}")
        except KeyboardInterrupt:
            pass