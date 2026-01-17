import numpy as np
import matplotlib.pyplot as plt
import scipy.special as sc
import scipy.integrate
from scipy.constants import c

# sigma_d = 0.000193
kk = 7
npoints = 2**kk + 1
# beta_y = 70.34
# q_y = 0.31
# R = beta_y * q_y
# omega0 = c/R
# bets = 700
# qs=0.002
# qp=10
# Dq = 0.271-0.28
# A = qp/bets/qs
#B = np.sqrt(bets)
# B = bets
# xi = qp/bets/qs

def total_weight(z, lmax=10, Dq=0.007, qp=10, bets=700, qs=0.002, ae1=0, ae2=0, sigma_d=0.000193):
    xi = qp/bets/qs

    weight = 0
    for l in range(-lmax, lmax + 1):
        # amplitude_weight = 1 / ( Dq - l*qs )
        if ae1 == 0:
            amplitude_weight = 1 / ( Dq - l*qs )
        else:
            amplitude_weight = dispersion_integral(Dq - l*qs, ae1, ae2)
        weight += 1.j**(-l) * w_l(z, l, qp=qp, bets=bets, qs=qs, sigma_d=sigma_d) * amplitude_weight
    amp = np.abs(weight)
    phase = np.angle(weight) - xi * z
    return amp, phase

def w0_l(xi, ll):
    #xi = (qp*sigma_z/bets/qs)**2
    gd = np.exp(-xi)
    mbessel = sc.iv(ll, xi)
    return gd*mbessel

def w_l(z, ll, qp=10, bets=700, qs=0.002, sigma_d=0.000193):
    xi = qp/bets/qs

    # sigma_d = 0.000142
    xmin = -20*sigma_d
    xmax = -xmin
    delta = np.linspace(xmin, xmax, npoints)

    d_delta = delta[1] - delta[0]

    gd = np.exp(-delta**2/2./sigma_d**2)
    radius = np.sqrt(z**2 + (bets*delta)**2)
    bessel = sc.jv(-ll, xi * radius)
    expo = ((z - 1.j*bets*delta)/radius)**ll
    # expo = ((z - 1.j*B*delta)/radius)**l
    # integral = scipy.integrate.romb(radius*gd*bessel*expo.real, d_delta)
    integral = scipy.integrate.romb(gd*bessel*expo, d_delta)

    #integral = np.sum(gd*bessel*expo.real)*d_delta
    return integral

def lagguere_coefficient(z, n, ll, sigma_z=0.10, bets=700):
    A = np.exp(-z**2/2./sigma_z**2) / (4.*sigma_z)**(np.abs(ll)) / bets
    q = np.linspace(-10*sigma_z, 10*sigma_z, npoints)
    expo = np.sqrt(z**2 + q**2)**(np.abs(ll) - ll) * (z - 1.j*q)**ll

    genlag_func = sc.genlaguerre(n,ll)
    genlag = genlag_func((z**2 + q**2)/4./sigma_z**2)
    integral = scipy.integrate.romb(A * expo * genlag)
    return integral


def dispersion_integral(dq, ae1, ae2):
    q = - dq/ae1 + 0.j
    ratio = ae2/ae1

    if ratio == 1:
        if type(q) is np.ndarray:
            mask1 = np.abs(q) > 700
            Dl = np.zeros_like(q)
            Dl[mask1] = (( 1 - q ) / (2*ae1))[mask1]
            Dl[~mask1] = (( 1 - q - q**2 * np.exp(q) * sc.exp1(q) ) / (2*ae1))[~mask1]
        elif np.abs(q) > 700:
            Dl = ( 1 - q ) / (2*ae1)
        else:
            Dl = ( 1 - q - q**2 * np.exp(q) * sc.exp1(q) ) / (2*ae1)
    else:
        Dl1 = 1 - ratio
        if type(q) is np.ndarray:
            mask2 = np.abs(q) > 700
            exp2 = np.zeros_like(q)
            exp2[mask2] = 1/q[mask2]
            exp2[~mask2] = (np.exp(q) * sc.exp1(q))[~mask2]
        elif np.abs(q) > 700:
            exp2 = (1/q)
        else:
            exp2 = (np.exp(q) * sc.exp1(q))
        Dl2 = - (q + ratio - ratio * q) * exp2

        if type(q) is np.ndarray:
            mask3 = np.abs(q/ratio) > 700
            exp3 = np.zeros_like(q)
            exp3[mask3] = (ratio/q)[mask3]
            exp3[~mask3] = (np.exp(q/ratio) * sc.exp1(q/ratio))[~mask3]
        elif np.abs(q/ratio) > 700:
            exp3 = (ratio/q)
        else:
            exp3 = (np.exp(q/ratio) * sc.exp1(q/ratio))
        Dl3 = ratio * exp3

        Dl = (Dl1 + Dl2 + Dl3) / (ae1 * (1 - ratio)**2)

    return Dl

