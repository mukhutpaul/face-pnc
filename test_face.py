import cv2
import insightface

# charger modèle
app = insightface.app.FaceAnalysis()
app.prepare(ctx_id=0)

# charger image
img = cv2.imread("photo.JPG")

faces = app.get(img)

print("Visages détectés :", len(faces))

if len(faces) > 0:
    embedding = faces[0].embedding
    print("Taille embedding :", len(embedding))
    print("OK reconnaissance fonctionne")
else:
    print("Aucun visage détecté")