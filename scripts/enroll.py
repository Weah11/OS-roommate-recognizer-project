from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
from roommate_recognizer.recognition.engine import FaceEngine

register_heif_opener()


def load_image(path):
    try:
        with Image.open(path) as photo:
            photo = ImageOps.exif_transpose(photo).convert("RGB")
            return cv2.cvtColor(np.array(photo), cv2.COLOR_RGB2BGR)
    except Exception as error:
        print(f"Could not read {path}: {error}")
        return None


engine = FaceEngine()
names, embeddings = [], []

for person in Path("data/enrolled").iterdir():
    if not person.is_dir():
        continue
    for photo in person.iterdir():
        image = load_image(photo)
        if image is None:
            continue
        faces = engine.embed_faces(image)
        if len(faces) != 1:
            print(f"Skipped {photo}: found {len(faces)} faces")
            continue
        names.append(person.name)
        embeddings.append(faces[0])

np.savez("data/enrolled/gallery.npz", names=np.array(names), embeddings=np.array(embeddings))
print(f"Enrolled {len(names)} photos")