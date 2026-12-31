"""Part II -- time evolution of r e^{i psi} in the complex plane (non-co-moving frame, all omega_i = 1)."""
import numpy as np
from common import *
from sde import *
res = {}
N, k, dt, t_end = 1000, 2.0, 0.01, 20.0
fig, axs = plt.subplots(2, 2, figsize=(6.0, 5.6), subplot_kw=dict(projection='polar'))
for index, (ax, T) in enumerate(zip(axs.flat, (0.0, 1.0, 1.4, 1.6))):
    panel(ax, 'abcd'[index])
    r = np.random.default_rng(int(100*T)+3); p = r.uniform(0, 2*np.pi, N); w = np.ones(N)
    zs = [np.mean(np.exp(1j*p))]
    for i in range(int(t_end/dt)):
        dW, dZ = increments(r, dt, (N,)); p = step_taylor(p, w, k, T, dt, dW, dZ); zs.append(np.mean(np.exp(1j*p)))
    zs = np.array(zs); t = np.arange(len(zs))*dt
    sc = ax.scatter(np.angle(zs[::5]), np.abs(zs[::5]), c=t[::5], s=5,
                    cmap=TIME_MAP, vmin=0, vmax=t_end, rasterized=True)
    D = T**2/2; rs = r_star_identical(k, D)
    ax.plot(np.linspace(0, 2*np.pi, 200), np.full(200, rs), color=BLACK, lw=0.6, ls='--')
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0], labels=['', '0.5', '', '1'])
    ax.set_title(r'$T=%g$ ($D=%.2f$, $r_\star=%.2f$)' % (T, D, rs), fontsize=10.5, pad=10)
    ax.grid(True, axis='both', which='major')
    sel = t >= 15
    res[str(T)] = dict(D=D, r_star_exact=rs, r_mean_last5=float(np.abs(zs[sel]).mean()), r_max=float(np.abs(zs).max()), r_std_last5=float(np.abs(zs[sel]).std()),
                       psi_rate=float(np.polyfit(t[sel], np.unwrap(np.angle(zs[sel])), 1)[0]))
fig.subplots_adjust(wspace=0.48, hspace=0.38)
cb = fig.colorbar(sc, ax=axs, shrink=0.6, pad=0.08, ticks=[0, 5, 10, 15, 20])
cb.set_label(r'$t$')
cb.minorticks_off()
save(fig, 'p2_polar')
dump('p2_polar', res); print(res)
