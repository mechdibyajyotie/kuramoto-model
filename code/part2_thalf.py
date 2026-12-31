"""Part II -- how long does the noisy mean-field model need to synchronise as a function of N? (ensemble of realisations)"""
import numpy as np
from common import *
from sde import *
res = {}
Ns = [100, 300, 1000, 3000, 10000]; reps = 30; dt = 0.02; Tn = 1.0; D = 0.5
fig, ax = plt.subplots(figsize=(4.4, 2.8))
for k, c in ((2.0, BLUE), (5.0, RED)):
    rs = r_star_identical(k, D); lam = k/2-D; mean_t, sd_t = [], []
    for N in Ns:
        th = []
        for rep in range(reps):
            r = np.random.default_rng(1000*rep+N); p = r.uniform(0, 2*np.pi, N); w = np.zeros(N); t_half = np.nan
            for i in range(int(60/dt)):
                dW, dZ = increments(r, dt, (N,)); p = step_taylor(p, w, k, Tn, dt, dW, dZ)
                if np.abs(np.mean(np.exp(1j*p))) > 0.5*rs: t_half = (i+1)*dt; break
            th.append(t_half)
        mean_t.append(float(np.mean(th))); sd_t.append(float(np.std(th)/np.sqrt(reps)))
    sl = float(np.polyfit(np.log(Ns), mean_t, 1)[0])
    res[str(k)] = dict(N=Ns, t_half=mean_t, se=sd_t, slope_per_lnN=sl, slope_theory=1/(2*lam), lam=lam)
    ax.errorbar(Ns, mean_t, yerr=sd_t, fmt='o-' if k == 2.0 else 's--', color=c,
                ms=4, capsize=2, label=r'$k=%g$, slope %.2f' % (k, sl))
    print(k, res[str(k)], flush=True)
ax.set_xscale('log'); ax.set_xlabel(r'$N$'); ax.set_ylabel(r'Mean time $\langle t_{1/2}\rangle$'); ax.legend()
save(fig, 'p2_thalf'); dump('p2_thalf', res)
