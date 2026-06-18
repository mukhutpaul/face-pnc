from fastapi import FastAPI, UploadFile, File
import cv2
import faiss
import json
import insightface
import numpy as np
import os

app = FastAPI()

# Chargement au démarrage
face_app = insightface.app.FaceAnalysis()
face_app.prepare(ctx_id=0)

index = faiss.read_index("index.faiss")

with open("mapping.json", "r", encoding="utf-8") as f:
    filenames = json.load(f)


@app.post("/recognize")
async def recognize(file: UploadFile = File(...)):

    contents = await file.read()

    image = cv2.imdecode(
        np.frombuffer(contents, np.uint8),
        cv2.IMREAD_COLOR
    )

    faces = face_app.get(image)

    if len(faces) == 0:
        return {
            "success": False,
            "message": "Aucun visage détecté"
        }

    embedding = faces[0].embedding.astype(np.float32)

    D, I = index.search(
        np.array([embedding], dtype=np.float32),
        1
    )

    position = int(I[0][0])

    filename = os.path.splitext(filenames[position])[0]

    return {
        "success": True,
        "filename": filename,
        "distance": float(D[0][0])
    }