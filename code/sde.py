"""Euler-Maruyama, stochastic Heun and strong order-1.5 Taylor schemes for the noisy mean-field Kuramoto model
   dphi_i = f_i dt + T dW_i,   f_i = w_i + (k/N) sum_j sin(phi_j - phi_i)   (additive noise, intensity D = T^2/2).
All O(N) per step through the order parameter."""
import numpy as np
from scipy.special import ive

def drift(phi, w, k):
    z = np.mean(np.exp(1j*phi), axis=-1, keepdims=True)
    return w + k*np.imag(np.exp(-1j*phi)*z)

def Jv(phi, v, k):
    """(J v)_i = (k/N) sum_j cos(phi_j-phi_i)(v_j - v_i)  with J = df/dphi."""
    e = np.exp(1j*phi)
    z = np.mean(e, axis=-1, keepdims=True); zv = np.mean(e*v, axis=-1, keepdims=True)
    ce = np.exp(-1j*phi)
    return k*(np.real(ce*zv) - v*np.real(ce*z))

def step_euler(phi, w, k, T, dt, dW, dZ=None):
    return phi + drift(phi, w, k)*dt + T*dW

def step_heun(phi, w, k, T, dt, dW, dZ=None):
    f0 = drift(phi, w, k); pred = phi + f0*dt + T*dW
    return phi + 0.5*(f0 + drift(pred, w, k))*dt + T*dW       # additive noise: full T*dW in the corrector

def step_taylor(phi, w, k, T, dt, dW, dZ):
    f = drift(phi, w, k)
    # sum_j d^2 f_i / d phi_j^2 = -2 (f_i - w_i)  (identity for the all-to-all sine coupling)
    return phi + f*dt + T*dW + 0.5*dt**2*(Jv(phi, f, k) - T**2*(f - w)) + T*Jv(phi, dZ, k)

SCHEMES = {'Euler': step_euler, 'Heun': step_heun, 'Taylor 3/2': step_taylor}

def increments(rng, dt, shape):
    x1 = rng.standard_normal(shape); x2 = rng.standard_normal(shape)
    dW = np.sqrt(dt)*x1
    dZ = dt**1.5*(0.5*x1 + x2/(2*np.sqrt(3)))                 # Var = dt^3/3, Cov(dW,dZ) = dt^2/2
    return dW, dZ

def r_star_identical(k, D):
    """Stationary order parameter of identical oscillators with noise: r = I1(kr/D)/I0(kr/D)."""
    from scipy.optimize import brentq
    if D == 0: return 1.0 if k > 0 else 0.0
    if k <= 2*D: return 0.0
    F = lambda r: ive(1, k*r/D)/ive(0, k*r/D) - r
    return brentq(F, 1e-9, 1.0)
