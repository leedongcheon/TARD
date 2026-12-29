import torch
import numpy as np
from scipy.linalg import null_space
from scipy.special import iv, gamma, ive, loggamma

def pdf_vmf(x, mu, kappa):
    return torch.exp(kappa * torch.matmul(mu, x.T))[0]


def pdf_von_Mises(theta,mu,kappa):
    pdf = np.exp(kappa * np.cos(theta - mu)) / (2.0*np.pi*iv(0,kappa))
    return pdf

def rand_von_Mises(N,mu,kappa):


    if (type(N) is not int):
        raise TypeError("N must be a positive non-zero integer.")
    if N <= 0:
        raise Exception("N must be a positive non-zero integer.")

    if (type(mu) is not float) and (type(mu) is not int):
        raise TypeError("mu must be a real scalar number.")

    if (type(kappa) is not float) and (type(kappa) is not int):
        raise TypeError("kappa must be a positive float.")
    if kappa < 0:
        raise Exception("kappa must be a positive float.")


    float_epsilon = np.finfo(float).eps
    if kappa <= float_epsilon:
        theta = 2.0 * np.pi * np.random.rand(N,1)
        return theta


    a = 1.0 + np.sqrt(1.0 + 4.0 * kappa**2)
    b = (a - np.sqrt(2.0 * a)) / (2.0 * kappa)
    r = (1.0 + b**2) / (2.0 * b)

    counter = 0
    theta = np.zeros((N,1))

    while counter <= N-1:

        U1 = np.random.rand()
        U2 = np.random.rand()
        U3 = np.random.rand()

        z = np.cos(np.pi * U1)
        f = (1.0 + r *z) / (r + z)
        c = kappa * (r - f)

        if ( ((c * (2.0 - c) - U2) > 0.0)  or ((np.log(c/U2) + 1.0 - c) > 0.0) ):

            theta[counter] = np.mod(np.sign(U3 - 0.5) * np.arccos(f) + mu, 2*np.pi)
            counter += 1

    return theta

def rand_uniform_hypersphere(N,p):


    if (p<=0) or (type(p) is not int):
        raise Exception("p must be a positive integer.")

    if (N<=0) or (type(N) is not int):
        raise Exception("N must be a non-zero positive integer.")

    v = np.random.normal(0,1,(N,p))


    v = np.divide(v,np.linalg.norm(v,axis=1,keepdims=True))

    return v

def rand_t_marginal(kappa,p,N=1):

    if (kappa < 0) or ((type(kappa) is not float) and (type(kappa) is not int)):
        raise Exception("kappa must be a non-negative number.")

    if (p<=0) or (type(p) is not int):
        raise Exception("p must be a positive integer.")

    if (N<=0) or (type(N) is not int):
        raise Exception("N must be a non-zero positive integer.")


    b = (p - 1.0) / (2.0 * kappa + np.sqrt(4.0 * kappa**2 + (p - 1.0)**2 ))
    x0 = (1.0 - b) / (1.0 + b)
    c = kappa * x0 + (p - 1.0) * np.log(1.0 - x0**2)

    samples = np.zeros((N,1))

    for i in range(N):

        while True:

            Z = np.random.beta( (p - 1.0)/2.0, (p - 1.0)/2.0 )

            U = np.random.uniform(low=0.0,high=1.0)

            W = (1.0 - (1.0 + b) * Z) / (1.0 - (1.0 - b) * Z)

            if kappa * W + (p - 1.0)*np.log(1.0 - x0*W) - c >= np.log(U):

                samples[i] = W
                break

    return samples

def rand_von_mises_fisher(mu,kappa,N=1):


    eps = 10**(-8)
    norm_mu = np.linalg.norm(mu)
    if abs(norm_mu - 1.0) > eps:
        raise Exception("mu must be a unit vector.")

    if (kappa < 0) or ((type(kappa) is not float) and (type(kappa) is not int)):
        raise Exception("kappa must be a non-negative number.")

    if (N<=0) or (type(N) is not int):
        raise Exception("N must be a non-zero positive integer.")

    p = len(mu)

    mu = np.reshape(mu,(p,1))

    samples = np.zeros((N,p))

    t = rand_t_marginal(kappa,p,N)

    xi = rand_uniform_hypersphere(N,p-1)


    samples[:,[0]] = t

    samples[:,1:] = np.tile(np.sqrt(1 - t**2), (1, p-1)) * xi

    O = null_space(mu.T)
    R = np.concatenate((mu,O),axis=1)
    samples = np.dot(R,samples.T).T

    return samples
