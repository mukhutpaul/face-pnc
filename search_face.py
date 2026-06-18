import cv2
import faiss
import json
import insightface
import numpy as np

# Charger modèle
app = insightface.app.FaceAnalysis()
app.prepare(ctx_id=0)

# Charger index
index = faiss.read_index("index.faiss")

# Charger mapping
with open("mapping.json", "r", encoding="utf-8") as f:
    filenames = json.load(f)

# Photo à rechercher
img = cv2.imread("test.JPG")

if img is None:
    print("Image test introuvable")
    exit()

faces = app.get(img)

if len(faces) == 0:
    print("Aucun visage détecté")
    exit()

embedding = faces[0].embedding.astype(np.float32)

# Recherche du plus proche voisin
D, I = index.search(
    np.array([embedding], dtype=np.float32),
    1
)

position = int(I[0][0])
distance = float(D[0][0])

print("Fichier trouvé :", filenames[position])
print("Distance :", distance)