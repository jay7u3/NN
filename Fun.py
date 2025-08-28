from numpy import exp, sqrt, pi, maximum

def lineaire(x:float)->float: return x
def lineaire_prime(x:float)->float: return 1

def ReLU(x)->float: return maximum(0., x)
def ReLU_prime(x)->float: return (x > 0).astype(float)

def sigmoid(z): return 1/(1+exp(-z))
def sigmoid_prime(z): return sigmoid(z) * (1 - sigmoid(z))

