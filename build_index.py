import os
import cv2
import numpy as np
import faiss
import insightface
import json

# 1. Charger le modèle InsightFace
app = insightface.app.FaceAnalysis()
app.prepare(ctx_id=0)

# 2. Stockage des embeddings et des noms de fichiers
embeddings = []
filenames = []

# Dossier contenant les photos des policiers
image_folder = r"C:\bdd\images_destination"

# Vérification du dossier
if not os.path.exists(image_folder):
    print(f"❌ Dossier introuvable : {image_folder}")
    exit()

print(f"📂 Lecture des images depuis : {image_folder}")

# 3. Parcourir toutes les images
for file in os.listdir(image_folder):

    if not file.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    path = os.path.join(image_folder, file)

    try:
        img = cv2.imread(path)

        if img is None:
            print(f"⚠️ Image illisible : {file}")
            continue

        faces = app.get(img)

        if len(faces) == 0:
            print(f"⚠️ Aucun visage détecté : {file}")
            continue

        # On prend le premier visage détecté
        emb = faces[0].embedding.astype("float32")

        embeddings.append(emb)
        filenames.append(file)

        print(f"✅ Ajouté : {file}")

    except Exception as e:
        print(f"❌ Erreur sur {file} : {e}")

# Vérification
if len(embeddings) == 0:
    print("❌ Aucun embedding généré.")
    exit()

# 4. Conversion en tableau numpy
embeddings = np.array(embeddings, dtype=np.float32)

print(f"\n📊 Nombre de visages indexés : {len(embeddings)}")
print(f"📊 Dimension embedding : {embeddings.shape[1]}")

# 5. Création de l'index FAISS
dimension = embeddings.shape[1]

# Distance L2 (euclidienne)
index = faiss.IndexFlatL2(dimension)

# Ajout des embeddings
index.add(embeddings)

# 6. Sauvegarde de l'index
faiss.write_index(index, "index.faiss")

# 7. Sauvegarde du mapping index -> nom de fichier
with open("mapping.json", "w", encoding="utf-8") as f:
    json.dump(filenames, f, ensure_ascii=False, indent=4)

print("\n🎉 INDEX FAISS CRÉÉ AVEC SUCCÈS")
print(f"📁 Fichier index : index.faiss")
print(f"📁 Fichier mapping : mapping.json")
print(f"📊 Total policiers indexés : {len(filenames)}")