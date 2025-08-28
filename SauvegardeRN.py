import pickle

def enregistrer(Reseau, NomFichier: str) -> None:
    with open(NomFichier, "wb") as f:
        pickle.dump(Reseau, f)

def ouvrir(NomFichier: str):
    with open(NomFichier, "rb") as f:
        Reseau = pickle.load(f)
    return Reseau

