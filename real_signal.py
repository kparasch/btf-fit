import matplotlib.pyplot as plt
import numpy as np
import vlasov

import pandas as pd
import argparse

from scipy.optimize import minimize

# parser = argparse.ArgumentParser()
# parser.add_argument('--ae1', type=float, default=7.43e-4)
# 
# args = parser.parse_args()

data_y = np.loadtxt('tune__V.txt', dtype=complex)

data = pd.read_table('phase3_horizontal.txt')
data_y = np.unwrap(data['srdiag/tm/spark-h/PhaseC'].values)
# data = pd.read_table('phase2.txt')
# data_y = np.unwrap(-data['srdiag/tm/spark-v/PhaseC'].values)
data_x = np.linspace(0, 0.5, data_y.size)

qmin=0.15
qmax=0.17
# qmin=0.31
# qmax=0.36

#mask = np.logical_and(data_x < 0.36, data_x > 0.31)
mask = np.logical_and(data_x < qmax, data_x > qmin)

red_data_x = data_x[mask]

l_max = 10
q0 = 0.16
#q0 = 0.3343
phase_0 = 26
qs = 0.003
#qs = 0.00286
#ae1 = 6.5e-4
#ae2 = 8.33e-4
ae1 = 1.2e-3
dae = 1.3e-6
## ae1 = 1.2e-5
## dae = -1.6e-5
# ae1 = 0.6e-3
#ae2 = 2.1e-4
# dae = 1.3e-4
#ae2 = 5.4e-4
phase_list = np.linspace(1, 2.5, 1000)
ll_list = np.arange(-l_max, l_max+1)
freq_arr = red_data_x# np.linspace(-0.5, 0.5, 10000)

xi = 10.44
#xi = 4.95

def get_btf(freq, q0, qs, ae1, dae, xi):
    ae2 = ae1 + dae
    btf = np.zeros_like(freq, dtype=complex)
    for ll in ll_list:
        w0_l = vlasov.w0_l(xi, ll)
        btf += vlasov.dispersion_integral(freq - ll*qs - q0, ae1, ae2) * w0_l
    return btf

def get_btf_angle(freq, q0, qs, ae1, dae, xi, phase_0):
    btf = get_btf(freq, q0, qs, ae1, dae, xi)
    return np.angle(btf) + phase_0 

def get_chi2(args):
    q0, qs, ae1, dae, xi, phase_0 = args
    ang1 = get_btf_angle(freq_arr, q0, qs, ae1, dae, xi, phase_0)
    chi2 = np.sum((ang1 - data_y[mask])**2)
    print(chi2)
    return chi2

x0 = [q0, qs, ae1, dae, xi, phase_0]
res = minimize(get_chi2, x0, method='Nelder-Mead', tol=1e-2)
q0, qs, ae1, dae, xi, phase_0 = res.x
# q0, qs, ae1, dae, xi, phase_0 = x0
print(f"{q0=}")
print(f"{qs=}")
print(f"{ae1=}")
print(f"{dae=}")
print(f"{xi=}")
print(f"{phase_0=}")
print(f"Q'={xi**0.5/0.9e-3*qs}")
#btf = get_btf(freq_arr, q0, qs, ae1, ae2, xi)

# q0, qs, ae1, dae, xi, phase_0 = x0
q0, qs, ae1, dae, xi, phase_0 = res.x#x0
btf = get_btf(freq_arr, q0, qs, ae1, dae, xi)
fig1 = plt.figure(1)
ax1 = fig1.add_subplot(111)
ax1.plot(data_x, data_y)
ax1.plot(freq_arr, np.angle(btf) + phase_0)
# ax1.set_xlim(qmin-0.02, qmax+0.02)
# 
# mask_b = np.logical_and(data_x[mask] < 0.35, data_x[mask] > 0.32)
# chi2 = np.sum((np.angle(btf[mask_b]) + min_phase - np.angle(data_y[mask2]))**2)
# print(chi2)
plt.show()