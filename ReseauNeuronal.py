import numpy as np

class ReseauNeuronal:
    def __init__(self, tailles, f, f_prime, learning_rate=0.01):
        """
        tailles : liste des tailles des couches, ex. [3, 5, 1]
        f : fonction d'activation
        f_prime : dérivée de la fonction d'activation
        learning_rate : taux d'apprentissage λ
        """
        self.tailles = tailles
        self.f = f
        self.f_prime = f_prime
        self.lr = learning_rate
        self.poids = [np.random.randn(y, x) * np.sqrt(2. / x) for x, y in zip(tailles[:-1], tailles[1:])]
        self.biais = [np.zeros((y, 1)) for y in tailles[1:]]

    def propagation_avant(self, x):
        activations = [x]
        hs = []
        a = x
        for W, b in zip(self.poids, self.biais):
            h = W @ a + b
            hs.append(h)
            a = self.f(h)
            activations.append(a)
        return activations, hs

    def retropropagation(self, x, t):
        activations, hs = self.propagation_avant(x)
        e_layers = [None] * len(self.poids)

        # Erreur sur couche de sortie
        y = activations[-1]
        h_out = hs[-1]
        e_out = 2 * (y - t) * self.f_prime(h_out)
        e_layers[-1] = e_out

        # Rétropropagation vers couche cachée
        for l in range(2, len(self.tailles)):
            h = hs[-l]
            f_prime_h = self.f_prime(h)
            W_next = self.poids[-l + 1]
            e_next = e_layers[-l + 1]
            e_layers[-l] = f_prime_h * (W_next.T @ e_next)

        # Mise à jour des poids et biais
        for i in range(len(self.poids)):
            e = e_layers[i]
            a_prev = activations[i]
            self.poids[i] -= self.lr * (e @ a_prev.T)
            self.biais[i] -= self.lr * e

    def entrainer(self, X:list, Y:list, epochs:int):
        """
        X: liste des entrees
        Y: liste des sorties attendues
        """
        for epoch in range(epochs):
            for x, y in zip(X, Y):
                self.retropropagation(np.array(x).reshape(-1,1), np.array(y).reshape(-1,1))
