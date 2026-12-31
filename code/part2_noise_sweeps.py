"""Part II -- order parameter versus coupling for several noise strengths (identical and Lorentzian-distributed frequencies)."""
import numpy as np
from scipy.integrate import quad
from common import *
from sde import *
res = {}

def stationary(step, N, w, k, T, dt=0.02, t_end=100.0, t_avg=30.0, seed=0):
    r = np.random.default_rng(seed); p = r.uniform(0, 2*np.pi, N); rr = []
    for i in range(int(round(t_end/dt))):
        dW, dZ = increments(r, dt, (N,)); p = step(p, w, k, T, dt, dW, dZ)
        if (i+1)*dt > t_end-t_avg: rr.append(np.abs(np.mean(np.exp(1j*p))))
    return float(np.mean(rr)), float(np.std(rr))

# ---------- A. identical oscillators ----------
Ts = [0.0, 0.5, 1.0, 1.5]; ksA = np.linspace(0.1, 5.0, 26); N = 1000
import json, os
A = {}
cA = os.path.join(RES, 'p2_noise_A.json')
if os.path.exists(cA):
    JA = json.load(open(cA))['A']
    for T in Ts: A[T] = list(zip(JA['r'][str(T)], JA['r_std'][str(T)]))
else:
    for T in Ts:
        A[T] = [stationary(step_taylor, N, np.zeros(N), k, T, seed=int(1000*k)+int(10*T)) for k in ksA]
        print('A: T=%g done' % T, flush=True)
res['A'] = dict(T=Ts, ks=ksA.tolist(), r={str(T): [a[0] for a in A[T]] for T in Ts}, r_std={str(T): [a[1] for a in A[T]] for T in Ts},
                r_exact={str(T): [r_star_identical(k, T**2/2) for k in ksA] for T in Ts}, kc={str(T): T**2 for T in Ts})
dump('p2_noise_A', res)

fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.8))
styles = dict(zip(Ts, zip((BLUE, LIGHT_BLUE, RED, LIGHT_RED), SERIES_LINES, SERIES_MARKERS)))
ax = axs[0]
kf = np.linspace(0.02, 5, 400)
for T in Ts:
    D = T**2/2
    color, line, marker = styles[T]
    ax.plot(kf, [r_star_identical(k, D) for k in kf], color=color, ls=line)
    ax.plot(ksA, [a[0] for a in A[T]], marker, color=color, mfc='none', ms=4, label=r'$T=%g$ ($k_c=%.2f$)' % (T, T**2))
ax.set_xlabel(r'$k$'); ax.set_ylabel(r'$\langle r\rangle$'); ax.legend(loc='lower right'); panel(ax, '(a)')
ax = axs[1]
x = np.linspace(0.05, 14, 400); ax.plot(x, [r_star_identical(xx, 1.0) for xx in x], 'k-', lw=1.0, label=r'exact: $r=I_1(kr/D)/I_0(kr/D)$')
for T in Ts[1:]:
    D = T**2/2
    color, _, marker = styles[T]
    ax.plot(ksA/D, [a[0] for a in A[T]], marker, color=color, mfc='none', ms=4, label=r'$T=%g$' % T)
ax.axvline(2, color=BLACK, ls=':', lw=0.8); ax.set_xlim(0, 14); ax.set_xlabel(r'$k/D$ , $D=T^2/2$'); ax.set_ylabel(r'$\langle r\rangle$'); ax.legend(loc='lower right'); panel(ax, '(b)')
fig.subplots_adjust(wspace=0.35)
save(fig, 'p2_noise_identical')

# ---------- B. Lorentzian frequencies (gamma = 1/2) ----------
gam = 0.5; NB = 8000
w = gam*np.tan(np.pi*((np.arange(NB)+0.5)/NB-0.5)); w = np.clip(w, -40, 40)
TsB = [0.0, np.sqrt(0.5), 1.0]                      # D = 0, 0.25, 0.5
ksB = np.linspace(0.6, 3.6, 21)
B = {}
cB = os.path.join(RES, 'p2_noise_B.json')
if os.path.exists(cB):
    JB = json.load(open(cB))['B']
    for i, T in enumerate(TsB): B[T] = [(x, 0.0) for x in JB['r'][str(i)]]
else:
    for T in TsB:
        B[T] = [stationary(step_heun, NB, w, k, T, dt=0.02, t_end=100.0, t_avg=25.0, seed=int(1000*k)+7) for k in ksB]
        print('B: T=%g done' % T, flush=True)
# Sakaguchi integral (checked against the closed form 2(gamma+D) for the Lorentzian)
def kc_formula(D, g):
    I = quad(lambda x: D/(D**2+x**2)*g(x), -np.inf, np.inf, limit=200)[0]
    return 2/I
lorg = lambda x: gam/(np.pi*(gam**2+x**2))
res['B'] = dict(T=[float(t) for t in TsB], ks=ksB.tolist(), r={str(i): [a[0] for a in B[T]] for i, T in enumerate(TsB)},
                kc_theory=[2*(gam+T**2/2) for T in TsB], kc_integral=[kc_formula(T**2/2, lorg) if T > 0 else 2*gam for T in TsB])
# extrapolated onset: straight line through the two lowest points with r^2 > 0.005 (above the finite-size floor)
kc_fit = []
for i, T in enumerate(TsB):
    r2 = np.array([a[0] for a in B[T]])**2; idx = np.where(r2 > 0.005)[0][:2]
    x1, x2 = ksB[idx]; y1, y2 = r2[idx]; kc_fit.append(float(x1 - y1*(x2-x1)/(y2-y1)))
res['B']['kc_fit'] = kc_fit
print(res['B'])
dump('p2_noise_B', res)
fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.8))
ax = axs[0]
colsB = [BLUE, RED, BLACK]
for i, T in enumerate(TsB):
    D = T**2/2; ax.plot(ksB, [a[0] for a in B[T]], SERIES_MARKERS[i], color=colsB[i], mfc='none', ms=4, label=r'$D=%.2f$' % D)
    ax.axvline(2*(gam+D), color=colsB[i], ls=':', lw=1.0)
kf = np.linspace(1.0, 3.6, 200); ax.plot(kf, np.sqrt(1-1.0/kf), '-', color=BLUE, lw=1.0)
ax.set_xlabel(r'$k$'); ax.set_ylabel(r'$\langle r\rangle$'); ax.legend(loc='upper left'); panel(ax, '(a)')
ax.text(2.2, 0.05, r'dotted: $k_c=2(\gamma+D)$', fontsize=7)
ax = axs[1]
Dg = np.linspace(0, 1.2, 100)
ax.plot(Dg, 2*(gam+Dg), color=BLUE, label=r'Lorentzian, $\gamma=\frac{1}{2}$: $2(\gamma+D)$')
sg = 1.0; gau = lambda x: np.exp(-x**2/(2*sg**2))/(sg*np.sqrt(2*np.pi))
ax.plot(Dg[1:], [kc_formula(D, gau) for D in Dg[1:]], color=RED, ls='--', label=r'Gaussian, $\sigma=1$')
ax.plot(Dg, 2*Dg, color=BLACK, ls='-.', label=r'identical, $2D$')
ax.plot([T**2/2 for T in TsB], kc_fit, 'o', color=BLUE, mfc='white', ms=5, label='simulation (extrapolated onset)')
ax.set_xlabel(r'$D=T^2/2$'); ax.set_ylabel(r'$k_c$'); ax.legend(loc='upper left'); panel(ax, '(b)')
fig.subplots_adjust(wspace=0.35)
save(fig, 'p2_noise_lorentz')
