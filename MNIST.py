import struct
import ReseauNeuronal
import Fun
import SauvegardeRN
import numpy as np

def ouvrir_images(fichier):
    with open(fichier, "rb") as f:
        _ = struct.unpack(">I", f.read(4))[0]   # magic number (ignoré)
        nb = struct.unpack(">I", f.read(4))[0]
        hauteur = struct.unpack(">I", f.read(4))[0]
        largeur = struct.unpack(">I", f.read(4))[0]

        data = []
        for _ in range(nb):
            image = []
            for _ in range(hauteur):
                ligne = list(f.read(largeur))
                image.append(ligne)
            data.append(image)
    return data


def ouvrir_etiquettes(fichier, nb):
    with open(fichier, "rb") as f:
        _ = f.read(8)   # ignorer l'entête
        data = list(f.read(nb))
    return data


def print_image_nombres(image):
    for i in range(28):
        for j in range(28):
            val = image[i][j]
            if val < 100:
                print("0", end="")
            if val < 10:
                print("0", end="")
            print(val, end=" ")
        print()


def print_image_degrade(image):
    for i in range(28):
        for j in range(28):
            val = image[i][j]
            if val < 52 * 1:
                char = " "
            elif val < 52 * 2:
                char = "░"
            elif val < 52 * 3:
                char = "▒"
            elif val < 52 * 4:
                char = "▓"
            else:
                char = "█"
            print(char, end="")
        print()


# Chargement des données MNIST
images = ouvrir_images("train-images-idx3-ubyte")
etiquettes = ouvrir_etiquettes("train-labels-idx1-ubyte", len(images))



def train(images, etiquettes, batch_size=32):
    # Normalisation
    X = np.array(images, dtype=float) / 255.0
    Y = np.array([[1 if j == etiquettes[i] else 0 for j in range(10)] for i in range(len(etiquettes))], dtype=float)

    RN = ReseauNeuronal.ReseauNeuronal(
        [28*28, 256, 128, 10],
        Fun.ReLU,
        Fun.ReLU_prime,
        learning_rate=0.01
    )

    print("Appuyer sur 'y' pour entraîner le modèle.")
    while input() == "y":
        # Mélange des données pour chaque epoch
        indices = np.arange(len(X))
        np.random.shuffle(indices)
        X_shuffled = X[indices]
        Y_shuffled = Y[indices]

        # Parcours par mini-batch
        for start in range(0, len(X), batch_size):
            end = start + batch_size
            batch_X = X_shuffled[start:end]
            batch_Y = Y_shuffled[start:end]

            # Entrainer le réseau sur le mini-batch
            RN.entrainer(batch_X, batch_Y, epochs=1)

        # Calcul du taux de réussite sur les 100 premières images
        reussi = 0
        for i in range(100):
            y_pred, _ = RN.propagation_avant(np.array(X[i]).reshape(-1,1))
            pred = np.argmax(y_pred[-1])
            if pred == etiquettes[i]:
                reussi += 1
        
        SauvegardeRN.enregistrer(RN, "RN1.pkl")

        print("Taux de réussite:", reussi/100)
        print("Appuyer sur 'y' pour entraîner le modèle.")

def predire():
    NomFichier = input("Nom du fichier du reseau de neurones :")
    RN = SauvegardeRN.ouvrir(NomFichier)
    while True:
        index = int(input("Choisir une image:"))
        print(print_image_degrade(images[index]))
        print(etiquettes[index])
        y_pred, _ = RN.propagation_avant(np.array(images[index]).reshape(-1,1))
        pred = np.argmax(y_pred[-1])
        print("Numero predit par le reseau de neurones:", pred)

#train(images, etiquettes, batch_size=32)
predire()


