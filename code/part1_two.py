"""Part I -- two coupled Kuramoto oscillators: all calculations and figures (re-done)."""
import numpy as np
from common import *
res = {}

# ------------------------------------------------------------------
# convention: theta1' = w1 + K1 sin(th2-th1), theta2' = w2 + K2 sin(th1-th2),  phi = th1-th2
#   phi' = dw - (K1+K2) sin(phi),  dw=w1-w2 ;  locked iff |dw| < K1+K2
# ------------------------------------------------------------------
def rhs2(y, t, w1, w2, K1, K2):
    th1, th2 = y[0], y[1]
    return np.array([w1 + K1*np.sin(th2-th1), w2 + K2*np.sin(th1-th2)])

# ---------- Fig A: streamplots in the (theta1,theta2) torus, K1=K2=K/2 ----------
fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.2))
w1, w2 = -1.0, 1.0
x = np.linspace(-np.pi, np.pi, 19)[:-1] + np.pi/18
X, Y = np.meshgrid(x, x)
for ax, K, lab in zip(axs, (1.0, 2.5), ('(a)', '(b)')):
    U = w1 + K/2*np.sin(Y-X); V = w2 + K/2*np.sin(X-Y)
    sp = np.hypot(U, V)
    arrows = ax.quiver(X, Y, U/sp, V/sp, sp, cmap=SPEED_MAP,
                       norm=mpl.colors.Normalize(0, np.sqrt(2) * 2.25),
                       pivot='mid', scale=19, width=0.006, headwidth=4)
    panel(ax, lab)
    ax.set_xlabel(r'$\theta_1$'); ax.set_ylabel(r'$\theta_2$'); ax.set_aspect('equal')
    ax.set_xlim(-np.pi, np.pi); ax.set_ylim(-np.pi, np.pi)
    ax.set_xticks([-np.pi, 0, np.pi]); ax.set_xticklabels([r'$-\pi$', '0', r'$\pi$'])
    ax.set_yticks([-np.pi, 0, np.pi]); ax.set_yticklabels([r'$-\pi$', '0', r'$\pi$'])
    dwab = w2-w1
    if K > abs(dwab):
        ph = np.arcsin(dwab/K)                 # theta2-theta1 at the stable lock
        xs = np.array([-np.pi, np.pi])
        for offset in (ph, ph - 2*np.pi):
            ax.plot(xs, xs + offset, '-', color=RED, lw=1.5,
                    label='Stable line' if offset == ph else None)
        ph2 = np.pi-ph
        for s in (ph2, ph2-2*np.pi):
            ax.plot(xs, xs+s, '--', color=BLACK, lw=1.4)
        ax.plot([], [], '--', color=BLACK, lw=1.4, label='Unstable line')
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.18), ncols=2)
    ax.set_title(r'$K=%.1f$, %s' % (K, 'drifting' if K < abs(dwab) else 'locked'))
    ax.grid(False)
fig.subplots_adjust(right=0.83, wspace=0.38)
scale_ax = fig.add_axes((0.87, 0.24, 0.016, 0.50))
scale = fig.colorbar(arrows, cax=scale_ax, label='Phase speed', ticks=[0, 1, 2, 3])
scale.minorticks_off()
save(fig, 'p1_two_streamplot')
res['streamplot'] = dict(w1=w1, w2=w2, Kc=abs(w2-w1), phi_star_K2p5=float(np.arcsin(2/2.5)))

# ---------- Fig B: 1-D phase portraits  phi' = w - K sin(phi) ----------
fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.3), sharey=True)
ph = np.linspace(-np.pi, np.pi, 400); w = 1.0
for index, (ax, K, ttl) in enumerate(zip(axs, (0.6, 1.0, 1.6), (r'$K<\omega$', r'$K=\omega$', r'$K>\omega$'))):
    panel(ax, 'abc'[index])
    ax.plot(ph, w-K*np.sin(ph), color=BLUE); ax.axhline(0, color=BLACK, lw=0.8)
    if K > w:
        a = np.arcsin(w/K)
        ax.plot(a, 0, 'o', color=RED, ms=6, label='stable'); ax.plot(np.pi-a, 0, 'o', mfc='white', mec='k', ms=6, label='unstable')
        ax.annotate('', xy=(a-0.5, 0), xytext=(a-1.3, 0), arrowprops=dict(arrowstyle='->', color=RED))
        ax.annotate('', xy=(a+0.55, 0), xytext=(a+1.35, 0), arrowprops=dict(arrowstyle='<-', color=RED))
        ax.annotate('', xy=(np.pi-a+0.5, 0), xytext=(np.pi-a+0.1,0), arrowprops=dict(arrowstyle='->', color=BLACK))
        ax.legend(loc='lower left')
    elif K == w:
        ax.plot(np.pi/2, 0, 'D', mfc=BLUE, mec='k', ms=6, label='half-stable')
        ax.legend(loc='lower left')
    else:
        for xx in (-1.8, 0.0, 1.8):
            ax.annotate('', xy=(xx+0.5, 0.0), xytext=(xx, 0.0), arrowprops=dict(arrowstyle='->', color=GREY))
    ax.set_xlabel(r'$\phi$'); ax.set_title(ttl); ax.set_xticks([-np.pi, 0, np.pi]); ax.set_xticklabels([r'$-\pi$', '0', r'$\pi$'])
axs[0].set_ylabel(r'$\dot\phi=\omega-K\sin\phi$')
save(fig, 'p1_two_portraits')

# ---------- Fig C: saddle-node bifurcation diagram + SNIC scaling ----------
Ks = np.linspace(1.0, 3.0, 400); w = 1.0
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.7))
ax = axs[0]
a = np.arcsin(w/Ks)
ax.plot(Ks, a, color=RED, label=r'stable: $\arcsin(\omega/K)$'); ax.plot(Ks, np.pi-a, '--', color=BLACK, label=r'unstable: $\pi-\arcsin(\omega/K)$')
ax.plot([1.0], [np.pi/2], 'D', color=BLUE, mec='k', zorder=5)
ax.set_xlabel(r'$K$'); ax.set_ylabel(r'$\phi^*$'); ax.set_yticks([0, np.pi/2, np.pi]); ax.set_yticklabels(['0', r'$\pi/2$', r'$\pi$'])
ax.legend(loc='center right'); ax.set_title(r'saddle-node at $K_c=\omega$'); panel(ax, '(a)')
# drift period: numerics vs 2 pi / sqrt(w^2-K^2)
ax = axs[1]
Kd = np.linspace(0.05, 0.995, 40); Tn = []
for K in Kd:
    # integrate phi' = w - K sin(phi) exactly with RK4, measure time for phi to advance 2 pi
    f = lambda y, t: np.array([w-K*np.sin(y[0])])
    dt = 2e-3; y = np.array([0.0]); t = 0.0; ph0 = 0.0
    # one full revolution
    while y[0] < 2*np.pi:
        y1 = rk4(f, y, t, t+dt, dt); 
        if y1[0] >= 2*np.pi:
            t += dt*(2*np.pi-y[0])/(y1[0]-y[0]); break
        y, t = y1, t+dt
    Tn.append(t)
Kfine = np.linspace(0.0, 0.999, 400)
ax.plot(Kfine, 2*np.pi/np.sqrt(w**2-Kfine**2), color=BLUE, label=r'$2\pi/\sqrt{\omega^2-K^2}$')
ax.plot(Kd, Tn, 'o', color=RED, ms=3.5, label='RK4 (one revolution)')
ax.set_ylim(0, 40); ax.set_xlabel(r'$K$'); ax.set_ylabel(r'period of $\phi$'); ax.legend()
ax.set_title(r'period $\propto(K_c-K)^{-1/2}$'); panel(ax, '(b)')
res['snic_period_maxrelerr'] = float(np.max(np.abs(np.array(Tn)-2*np.pi/np.sqrt(w**2-Kd**2))/(2*np.pi/np.sqrt(w**2-Kd**2))))
save(fig, 'p1_two_snb')

# ---------- Fig D: phase locking with K2 varied ----------
w1, w2, K1 = 2.0, 0.2, 1.0
K2s = [0.1, 0.6, 0.8, 1.5, 5.0, 7.0]
fig, axs = plt.subplots(2, 3, figsize=(6.6, 3.9), sharex=True)
tt = None; phis = {}
for ax, K2 in zip(axs.flat, K2s):
    t, y = rk4(lambda y, t: rhs2(y, t, w1, w2, K1, K2), np.array([0.0, np.pi]), 0, 8, 0.002, record=True, every=5)
    ax.plot(t, y[:, 0], color=BLUE, label=r'$\theta_1$'); ax.plot(t, y[:, 1], color=RED, label=r'$\theta_2$')
    ax.plot([0, 0], [0, np.pi], 'ko', ms=3)
    Kt = K1+K2; verdict = 'locked' if Kt > w1-w2+1e-12 else ('critical' if abs(Kt-(w1-w2)) < 1e-12 else 'drifting')
    ax.set_title(r'$K_2=%.1f$, %s' % (K2, verdict), fontsize=10.5)
    phis[K2] = (t, y[:, 0]-y[:, 1])
for ax in axs[1]: ax.set_xlabel(r'$t$')
for ax in axs[:, 0]: ax.set_ylabel(r'$\theta$')
axs[0, 0].legend()
fig.subplots_adjust(wspace=0.4, hspace=0.35)
save(fig, 'p1_two_lock_K2')
fig, ax = plt.subplots(figsize=(5.6, 3.0))
for (K2, (t, p)), c, style in zip(phis.items(), SERIES_COLORS, SERIES_LINES):
    ax.plot(t, p, color=c, ls=style, label=r'$K_2=%.1f$' % K2)
    Kt = K1+K2
    if Kt > w1-w2: ax.axhline(np.arcsin((w1-w2)/Kt), color=c, ls=':', lw=1)
ax.axhline(np.pi/2, color=BLACK, lw=0.6, ls='--'); ax.text(8.05, np.pi/2, r'$\pi/2$', va='center', fontsize=8)
ax.set_xlabel(r'$t$'); ax.set_ylabel(r'$\phi=\theta_1-\theta_2$'); ax.legend(ncol=3, loc='upper left'); ax.set_xlim(0, 8)
save(fig, 'p1_two_phi_K2')
# marginal case: phi - pi/2 ~ 1/t
t, y = rk4(lambda y, t: rhs2(y, t, w1, w2, K1, 0.8), np.array([0.0, np.pi]), 0, 4000, 0.01, record=True, every=100)
p = y[:, 0]-y[:, 1]
sel = t > 500
slope = np.polyfit(np.log(t[sel]), np.log(np.abs(p[sel]-np.pi/2)), 1)[0]
res['marginal_exponent'] = float(slope)
res['marginal_phi_end'] = float(p[-1])

# ---------- Fig E: two joggers on the unit circle ----------
w1, w2, K1, K2 = 1.0, 0.8, 1.0, 0.5
times = [0, 0.5, 1.0, 2.0, 4.0, 8.0]
t, y = rk4(lambda y, t: rhs2(y, t, w1, w2, K1, K2), np.array([0.0, np.pi]), 0, 8, 0.001, record=True, every=1)
fig, axs = plt.subplots(1, 6, figsize=(6.8, 1.35))
for ax, tj in zip(axs, times):
    i = int(round(tj/0.001))
    th = np.linspace(0, 2*np.pi, 200); ax.plot(np.cos(th), np.sin(th), color='#bbbbbb', lw=0.8)
    for k, (c, lab) in enumerate(((BLUE, r'$\theta_1$'), (RED, r'$\theta_2$'))):
        ax.plot(np.cos(y[i, k]), np.sin(y[i, k]), 'o', color=c, ms=6)
    ax.set_aspect('equal'); ax.axis('off'); ax.set_title(r'$t=%g$' % tj)
axs[0].plot([], [], 'o', color=BLUE, label=r'$\theta_1$'); axs[0].plot([], [], 'o', color=RED, label=r'$\theta_2$')
fig.legend(handles=axs[0].get_lines()[-2:], loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.12))
save(fig, 'p1_two_jogger')
phi_s = np.arcsin((w1-w2)/(K1+K2)); phi_end = y[-1, 0]-y[-1, 1]
rate = (K1+K2)*np.cos(phi_s)
# time to lock to 1% of initial distance
i_lock = np.argmax(np.abs((y[:, 0]-y[:, 1])-phi_s) < 1e-2*np.pi)
res['jogger'] = dict(phi_star=float(phi_s), phi_end=float(phi_end), phi_star_deg=float(np.degrees(phi_s)),
                     relax_rate=float(rate), t_lock_1pct=float(t[i_lock]),
                     omega_star=(w2*K1+w1*K2)/(K1+K2))

# ---------- Fig F: frequency locking, K1=K2=20 ----------
K1 = K2 = 20.0
cases = [(100., 200.), (100., 160.), (100., 150.), (100., 130.)]
fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.35), gridspec_kw={'wspace': 0.42})
freqres = []
for ax, (a, b) in zip(axs, cases):
    dt = 2e-4
    t, y = rk4(lambda y, t: rhs2(y, t, a, b, K1, K2), np.array([0.0, np.pi/2]), 0, 8.0, dt, record=True, every=5)
    # instantaneous frequencies are the vector field itself
    f1 = a + K1*np.sin(y[:, 1]-y[:, 0]); f2 = b + K2*np.sin(y[:, 0]-y[:, 1])
    sh = t <= 1.0
    ax.plot(t[sh], f1[sh], color=BLUE, lw=1.2); ax.plot(t[sh], f2[sh], color=RED, lw=1.2)
    dw = a-b; Kt = K1+K2
    # theory: time averages
    if abs(dw) < Kt:
        m1 = m2 = (b*K1+a*K2)/Kt
    else:
        Od = np.sign(dw)*np.sqrt(dw**2-Kt**2)
        m1 = a - K1*(dw-Od)/Kt; m2 = b + K2*(dw-Od)/Kt
    n0 = len(t)//8
    meas1 = (y[-1, 0]-y[n0, 0])/(t[-1]-t[n0]); meas2 = (y[-1, 1]-y[n0, 1])/(t[-1]-t[n0])
    ax.axhline(m1, color=BLUE, ls='--', lw=1.1); ax.axhline(m2, color=RED, ls='--', lw=1.1)
    ax.set_title(r'$|\Delta\omega|=%d$' % abs(dw), fontsize=10.5)
    ax.set_xlabel(r'$t$')
    ax.set_xticks([0, 0.5, 1])
    freqres.append(dict(w1=a, w2=b, theory=(m1, m2), measured=(meas1, meas2)))
axs[0].set_ylabel(r'$\dot\theta_i$ (instantaneous)')
save(fig, 'p1_two_freqlock')
res['freqlock'] = freqres

# ---------- Fig G: frequency-splitting bifurcation (K1=K2=K/2) ----------
w1, w2 = 0.5, -0.5         # report: w_i = {-0.5, 0.5}
Ks = np.linspace(0.0, 2.0, 81)
# vectorised RK4 over K
def f_vec(y, t):
    th1, th2 = y[0], y[1]
    return np.array([w1 + Ks/2*np.sin(th2-th1), w2 + Ks/2*np.sin(th1-th2)])
y0 = np.array([np.zeros_like(Ks), np.full_like(Ks, 2.0)])
dt = 0.01; Tburn, Tend = 100.0, 2100.0
y = rk4(f_vec, y0, 0, Tburn, dt); yb = y.copy(); y = rk4(f_vec, y, Tburn, Tend, dt)
m1 = (y[0]-yb[0])/(Tend-Tburn); m2 = (y[1]-yb[1])/(Tend-Tburn)
fig, ax = plt.subplots(figsize=(4.8, 3.0))
Kf = np.linspace(0, 2, 600); dwab = w1-w2
Od = np.where(Kf < dwab, np.sqrt(np.maximum(dwab**2-Kf**2, 0)), 0.0)
mean = (w1+w2)/2
ax.plot(Kf, mean+Od/2, color=BLUE, label=r'theory $\bar\omega\pm\frac{1}{2}\sqrt{\Delta\omega^2-K^2}$'); ax.plot(Kf, mean-Od/2, color=RED)
ax.plot(Ks, m1, 'o', color=BLUE, mfc='none', ms=3.8, label=r'RK4, oscillator 1'); ax.plot(Ks, m2, 's', color=RED, mfc='none', ms=3.8, label='RK4, oscillator 2')
ax.axvline(dwab, color=BLACK, ls=':', lw=1); ax.text(dwab+0.03, -0.45, r'$K_c=|\omega_1-\omega_2|=1$', fontsize=8)
ax.set_xlabel(r'$K$'); ax.set_ylabel(r'$\langle\dot\theta_i\rangle$'); ax.legend(loc='upper right')
save(fig, 'p1_two_splitting')
Kf_th = np.where(Ks < dwab, 0.5*np.sqrt(np.maximum(dwab**2-Ks**2, 0)), 0.0)
res['splitting'] = dict(max_abs_dev_osc1=float(np.max(np.abs(m1-(mean+Kf_th)))), max_abs_dev_osc2=float(np.max(np.abs(m2-(mean-Kf_th)))),
                        dev_at_Kc_neighbourhood=float(np.max(np.abs(m1-(mean+Kf_th))[(Ks>0.9)&(Ks<1.1)])))
dump('p1_two', res)
print(json_str := __import__('json').dumps(res, indent=1, default=float))
