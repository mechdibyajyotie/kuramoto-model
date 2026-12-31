"""Part II -- (i) the N=2 coherence analysis, (ii) Hamiltonian embedding of the Kuramoto model (numerical check)."""
import numpy as np
from common import *
res = {}

# ---------------- (i) N = 2 : r = cos(dphi/2) ----------------
def rdot(r, k, dw): return -0.5*dw*np.sqrt(1-r**2) + k*r*(1-r**2)
fig = plt.figure(figsize=(6.9, 2.7))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.15, 1.15], wspace=0.56)
ax = fig.add_subplot(gs[0])
th = np.linspace(0, 2*np.pi, 300); ax.plot(np.cos(th), np.sin(th), color='#bbbbbb', lw=0.8)
for dphi, c in ((2.4, RED), (1.2, BLUE), (0.3, BLACK)):
    p1, p2 = dphi/2, -dphi/2          # psi = 0
    z = 0.5*(np.exp(1j*p1)+np.exp(1j*p2))
    ax.plot([np.cos(p1), np.cos(p2)], [np.sin(p1), np.sin(p2)], 'o-', color=c, ms=4, lw=0.7)
    ax.annotate('', xy=(z.real, 0), xytext=(0, 0), arrowprops=dict(arrowstyle='-|>', color=c, lw=1.3, mutation_scale=8))
    ax.plot([], [], '-', color=c, lw=1.5, label=r'$\Delta\phi=%.1f$:  $r=%.2f$' % (dphi, z.real))
ax.set_aspect('equal'); ax.set_xlim(-1.15, 1.25); ax.set_ylim(-1.15, 1.15); ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1]); ax.grid(False)
ax.set_xlabel(r'Re'); ax.set_ylabel(r'Im'); panel(ax, '(a)')
handles, labels = ax.get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.225, -0.075),
           handlelength=1.4)
ax = fig.add_subplot(gs[1])
r = np.linspace(0, 1, 500)
for ratio, c, style in zip((0.6, 1.0, 1.5, 3.0), (GREY, LIGHT_BLUE, BLUE, RED), SERIES_LINES):
    ax.plot(r, rdot(r, ratio, 1.0), color=c, ls=style, label=r'$k/\Delta\omega=%.1f$' % ratio)
threshold = 1 / np.sqrt(2)
ax.axhline(0, color=BLACK, lw=0.7)
ax.axvline(threshold, color=BLACK, ls=':', lw=0.8)
ax.text(threshold, 0.72, r'$r=1/\sqrt{2}$', fontsize=9, ha='center',
        bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 1})
ax.set_xlabel(r'$r$'); ax.set_ylabel(r'$\dot r$'); panel(ax, '(b)')
handles, labels = ax.get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.64, -0.075),
           ncols=2, columnspacing=1.0)
ax = fig.add_subplot(gs[2])
for ratio, c, style in zip((0.6, 1.0, 1.5, 3.0), (GREY, LIGHT_BLUE, BLUE, RED), SERIES_LINES):
    # V(r) = -int rdot dr
    from scipy.integrate import cumulative_trapezoid
    V = -cumulative_trapezoid(rdot(r, ratio, 1.0), r, initial=0)
    ax.plot(r, V, color=c, ls=style)
    if ratio > 1:
        dphi = np.arcsin(1/ratio); rs = np.cos(dphi/2); ax.plot(rs, np.interp(rs, r, V), 'o', color=c, ms=4)
ax.set_xlabel(r'$r$'); ax.set_ylabel(r'$V(r)$'); panel(ax, '(c)')
save(fig, 'p2_two_r')

# numerical check of r* and of rdot formula: integrate N=2, check r(t) -> r*
k, w1, w2 = 3.0, 0.5, -0.5; dw = w1-w2
f = lambda y, t: np.array([w1 + k/2*np.sin(y[1]-y[0]), w2 + k/2*np.sin(y[0]-y[1])])
t, y = rk4(f, np.array([2.5, 0.0]), 0, 20, 0.002, record=True, every=1)
rr = np.cos((y[:, 0]-y[:, 1])/2)
rd_num = np.gradient(rr, t); rd_formula = rdot(rr, k, dw)
dphi = np.arcsin(dw/k)
res['two'] = dict(k=k, dw=dw, r_star_theory=float(np.cos(dphi/2)), r_star_sim=float(rr[-1]), r_star_wrong_formula_cos_arcsin=float(np.cos(dphi)),
                  rdot_formula_maxerr=float(np.max(np.abs(rd_num[5:-5]-rd_formula[5:-5]))),
                  Vpp_stable=float(k*(2*np.cos(dphi/2)**2-1)), r_unstable=float(np.cos((np.pi-dphi)/2)),
                  Vpp_unstable=float(k*(2*np.cos((np.pi-dphi)/2)**2-1)))
# also: sum conservation and psi constant
res['two']['sum_drift'] = float(np.ptp((y[:, 0]+y[:, 1]) - (w1+w2)*t))
print(res['two'])

# ---------------- (ii) Hamiltonian embedding ----------------
N = 5
rng = np.random.default_rng(7)
om = np.sort(rng.normal(0, 0.5, N)); k0 = 1.0
def eom(y):
    I, ph = y[:N], y[N:]
    sI = np.sqrt(I)
    dphi = ph[None, :]-ph[:, None]                 # phi_j - phi_i  [i,j]
    S, Cs = np.sin(dphi), np.cos(dphi)
    dI = -(2*k0/N)*sI*np.sum(sI[None, :]*(I[None, :]-I[:, None])*Cs, axis=1)
    dphi_t = om + (k0/N)*np.sum((2*sI[:, None]*sI[None, :] + np.sqrt(I[None, :]/I[:, None])*(I[:, None]-I[None, :]))*S, axis=1)
    return np.concatenate([dI, dphi_t])
def Hfun(y):
    I, ph = y[:N], y[N:]
    sI = np.sqrt(I); S = np.sin(ph[None, :]-ph[:, None])
    return np.sum(om*I) + (k0/N)*np.sum(sI[:, None]*sI[None, :]*(I[:, None]-I[None, :])*S)
# (a) invariant manifold: equal actions -> Kuramoto with k = 2 I k0
Ieq = 0.8; ph0 = rng.uniform(0, 2*np.pi, N)
kK = 2*Ieq*k0
kur = lambda y, t: om + kK/N*np.imag(np.exp(-1j*y)*np.sum(np.exp(1j*y)))
y0 = np.concatenate([np.full(N, Ieq), ph0])
T_end = 60.0; dt = 0.002
tt, Y = rk4(lambda y, t: eom(y), y0, 0, T_end, dt, record=True, every=25)
_, Yk = rk4(kur, ph0.copy(), 0, T_end, dt, record=True, every=25)
res['ham'] = dict(N=N, k=kK, max_action_dev=float(np.abs(Y[:, :N]-Ieq).max()), max_phase_dev_vs_kuramoto=float(np.abs(Y[:, N:]-Yk).max()),
                  H_drift=float(np.ptp([Hfun(y) for y in Y])), sumI_drift=float(np.ptp(Y[:, :N].sum(axis=1))))
# (b) perturb the actions: transversal growth when the phases lock ("action bursts")
dI0 = 1e-9
pert = rng.normal(size=N); pert -= pert.mean(); pert /= np.abs(pert).max()
y0p = np.concatenate([Ieq+dI0*pert, ph0])
tt, Yp = rk4(lambda y, t: eom(y), y0p, 0, 120.0, dt, record=True, every=50)
spread = np.max(Yp[:, :N], axis=1)-np.min(Yp[:, :N], axis=1)
ph = Yp[:, N:]; rt = np.abs(np.mean(np.exp(1j*ph), axis=1))
_, Yk2 = rk4(kur, ph0.copy(), 0, 120.0, dt, record=True, every=50)
rk_ = np.abs(np.mean(np.exp(1j*Yk2), axis=1))
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw=dict(wspace=0.4))
axs[0].plot(tt, rt, color=BLUE, label=r'Hamiltonian ($I_j$ perturbed)'); axs[0].plot(tt, rk_, '--', color=RED, label='Kuramoto')
axs[0].set_xlabel(r'$t$'); axs[0].set_ylabel(r'$r$'); panel(axs[0], '(a)')
handles, labels = axs[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.97), ncols=2)
axs[1].semilogy(tt, spread+1e-16, color=RED); axs[1].set_xlabel(r'$t$'); axs[1].set_ylabel(r'$\max_i I_i-\min_i I_i$'); panel(axs[1], '(b)')
axs[1].axhline(dI0*np.ptp(pert), color=BLACK, ls=':', lw=0.8)
save(fig, 'p2_ham')
selg = (tt > 2) & (tt < 10)
res['ham']['burst_growth_rate'] = float(np.polyfit(tt[selg], np.log(spread[selg]), 1)[0])
res['ham']['t_r_first_above_0p99'] = float(tt[np.argmax(rt > 0.99)]) if np.any(rt > 0.99) else None
res['ham']['t_spread_reaches_1e-3'] = float(tt[np.argmax(spread > 1e-3)]); res['ham']['t_spread_reaches_0p1'] = float(tt[np.argmax(spread > 0.1)]); res['ham']['t_spread_reaches_1'] = float(tt[np.argmax(spread > 1.0)])
res['ham'].update(H_drift_perturbed=float(np.ptp([Hfun(y) for y in Yp])/abs(Hfun(Yp[0]))), sumI_drift_perturbed=float(np.ptp(Yp[:, :N].sum(axis=1))), min_action=float(Yp[:, :N].min()),
                  spread_initial=float(spread[0]), spread_final=float(spread[-1]), spread_max=float(spread.max()), t_spread_max=float(tt[spread.argmax()]),
                  r_final=float(rt[-1]))
print(res['ham'])
dump('p2_two_ham', res)
