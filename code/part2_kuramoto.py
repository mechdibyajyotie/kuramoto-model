"""Part II -- noise-free mean-field model in the continuum limit: r(k) for Lorentzian and Gaussian g(omega)."""
import numpy as np, sys
from scipy.stats import norm
from scipy.optimize import brentq
from scipy.integrate import quad
from common import *

def mf_rhs(w, k):
    def f(ph, t):
        z = np.mean(np.exp(1j*ph))
        return w + k*np.imag(np.exp(-1j*ph)*z)
    return f
def run(w, k, T=300.0, dt=0.05, avg=60.0, seed=0, ret_phase=False):
    rng = np.random.default_rng(seed); N = len(w)
    ph = rng.uniform(0, 2*np.pi, N); f = mf_rhs(w, k)
    n1 = int(round((T-avg)/dt)); n2 = int(round(avg/dt))
    ph = rk4(f, ph, 0, n1*dt, dt); ph0 = ph.copy(); rs = []
    t = n1*dt
    for i in range(n2):
        # one RK4 step, record r
        k1 = f(ph, t); k2 = f(ph+0.5*dt*k1, t); k3 = f(ph+0.5*dt*k2, t); k4 = f(ph+dt*k3, t)
        ph = ph+dt/6*(k1+2*k2+2*k3+k4); t += dt
        rs.append(np.abs(np.mean(np.exp(1j*ph))))
    rs = np.array(rs)
    out = (rs.mean(), rs.std())
    if ret_phase: return out + ((ph-ph0)/avg,)
    return out

gam, sig = 0.5, 1.0
lor = lambda N: gam*np.tan(np.pi*((np.arange(N)+0.5)/N-0.5))
gau = lambda N: sig*norm.ppf((np.arange(N)+0.5)/N)
kc_lor = 2*gam; g0 = 1/(sig*np.sqrt(2*np.pi)); kc_gau = 2/(np.pi*g0)
gfun = lambda w: np.exp(-w**2/(2*sig**2))/(sig*np.sqrt(2*np.pi))
def r_gauss(k):
    if k <= kc_gau: return 0.0
    F = lambda r: k*quad(lambda p: np.cos(p)**2*gfun(k*r*np.sin(p)), -np.pi/2, np.pi/2)[0]-1
    return brentq(F, 1e-6, 1.0)
r_lor = lambda k: np.sqrt(np.maximum(1-kc_lor/k, 0))

ks = np.concatenate([np.linspace(0.3, 1.0, 5), np.linspace(1.1, 2.0, 10), np.linspace(2.25, 4.0, 8)])
import json, os
cache = os.path.join(RES, 'p2_kuramoto.json')
data = {}
if os.path.exists(cache):
    J = json.load(open(cache)); ks = np.array(J['ks'])
    z = np.zeros(len(ks))
    data[('lor', 10000)] = np.array([J['r_lor_N1e4'], z]).T; data[('lor', 1000)] = np.array([J['r_lor_N1e3'], z]).T; data[('gau', 10000)] = np.array([J['r_gau_N1e4'], z]).T
else:
    for name, wf, Ns in (('lor', lor, (1000, 10000)), ('gau', gau, (10000,))):
        for N in Ns:
            w = wf(N); out = []
            for k in ks:
                out.append(run(w, k, seed=int(k*100)+N))
            data[(name, N)] = np.array(out)
            print(name, N, 'done', flush=True)
# Kuramoto's plateau: <phi_dot_i> vs omega_i, Lorentzian, k=3, N=3000
N = 3000; w = lor(N); kp = 3.0
rm, rsd, vel = run(w, kp, T=300, avg=100, ret_phase=True, seed=5)
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.6))
ax = axs[0]
kf = np.linspace(0.3, 4.0, 300)
ax.plot(kf, r_lor(kf), color=BLUE, label='Lorentzian theory')
ax.plot(kf, [r_gauss(k) for k in kf], color=RED, ls='--', label='Gaussian theory')
ax.plot(ks, data[('lor', 10000)][:, 0], 'o', color=BLUE, mfc='none', ms=4, label=r'sim., Lor. $N=10^4$')
ax.plot(ks, data[('lor', 1000)][:, 0], 'x', color=BLUE, ms=4, label=r'sim., Lor. $N=10^3$')
ax.plot(ks, data[('gau', 10000)][:, 0], 's', color=RED, mfc='none', ms=4, label=r'sim., Gauss. $N=10^4$')
ax.axvline(kc_lor, color=BLUE, ls=':', lw=0.9); ax.axvline(kc_gau, color=RED, ls=':', lw=0.9)
ax.set_xlabel(r'$k$'); ax.set_ylabel(r'$r$'); h_, l_ = ax.get_legend_handles_labels(); fig.legend(h_, l_, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.2), columnspacing=1.1); panel(ax, '(a)'); ax.set_ylim(0, 1.0)
ax = axs[1]
sel = ks < 2.0
ax.plot(kf[kf > kc_lor], r_lor(kf[kf > kc_lor])**2, color=BLUE)
ax.plot(ks, data[('lor', 10000)][:, 0]**2, 'o', color=BLUE, mfc='none', ms=4)
ax.plot(kf[kf > kc_gau], np.array([r_gauss(k) for k in kf[kf > kc_gau]])**2, color=RED, ls='--')
ax.plot(ks, data[('gau', 10000)][:, 0]**2, 's', color=RED, mfc='none', ms=4)
ax.set_xlim(0.5, 2.6); ax.set_ylim(0, 0.65); ax.set_xlabel(r'$k$'); ax.set_ylabel(r'$r^2$'); panel(ax, '(b)')
ax = axs[2]
kr = kp*rm
ax.plot(w, vel, '.', color=BLUE, ms=1.5, label='simulation')
wl = np.linspace(-6, 6, 800); th = np.where(np.abs(wl) > kr, np.sign(wl)*np.sqrt(np.maximum(wl**2-kr**2, 0)), 0)
ax.plot(wl, th, color=RED, lw=1, label=r'$\pm\sqrt{\omega^2-(kr)^2}$')
ax.axvline(kr, color=BLACK, ls=':', lw=0.8); ax.axvline(-kr, color=BLACK, ls=':', lw=0.8)
ax.set_xlim(-6, 6); ax.set_ylim(-6, 6); ax.set_xlabel(r'$\omega_i$'); ax.set_ylabel(r'$\langle\dot\phi_i\rangle$'); ax.legend(loc='lower right'); panel(ax, '(c)')
fig.subplots_adjust(wspace=0.4)
save(fig, 'p2_kuramoto')
locked_sim = float(np.mean(np.abs(vel) < 0.02)); locked_th = float(2/np.pi*np.arctan(kr/gam))
res = dict(ks=ks.tolist(), kc_lor=kc_lor, kc_gau=kc_gau, kc_gau_closed=float(2*np.sqrt(2*np.pi)*sig/np.pi),
           r_lor_N1e4=data[('lor', 10000)][:, 0].tolist(), r_lor_N1e3=data[('lor', 1000)][:, 0].tolist(), r_gau_N1e4=data[('gau', 10000)][:, 0].tolist(),
           r_lor_th=[float(r_lor(k)) for k in ks], r_gau_th=[r_gauss(k) for k in ks],
           plateau=dict(k=kp, r_sim=float(rm), r_th=float(r_lor(kp)), locked_frac_sim=locked_sim, locked_frac_th=locked_th))
res['max_dev_lor_N1e4_above_kc'] = float(np.max(np.abs(np.array(res['r_lor_N1e4'])-np.array(res['r_lor_th']))[ks > 1.3]))
res['max_dev_gau_N1e4_above_kc'] = float(np.max(np.abs(np.array(res['r_gau_N1e4'])-np.array(res['r_gau_th']))[ks > 2.0]))
res['r_below_kc_lor_N1e4_max'] = float(np.max(np.array(res['r_lor_N1e4'])[ks < 0.95])); res['inv_sqrtN_1e4'] = 1/np.sqrt(1e4)
dump('p2_kuramoto', res); print(res)
