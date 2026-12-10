import csv
import time
import cv2
import numpy as np
import torch
from roommate_recognizer.recognition.engine import FaceEngine


def run_recognition(buffer, stop, dropped, csv_path, delay_ms, csv_lock, worker_id, threads):
    cv2.setNumThreads(threads)
    torch.set_num_threads(threads)
    engine = FaceEngine()
    gallery = np.load("data/enrolled/gallery.npz")
    names, embeddings = gallery["names"], gallery["embeddings"]

    with open(csv_path, "a", newline="") as file:
        writer = csv.writer(file)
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
                with csv_lock:
                    writer.writerow([frame.frame_id, frame.capture_time, finish, f"{latency:.1f}", result, dropped.value, worker_id])
                    file.flush()
                print(f"worker={worker_id} frame={frame.frame_id} latency={latency:.0f}ms dropped={dropped.value} {result}")
        except KeyboardInterrupt:
            pass