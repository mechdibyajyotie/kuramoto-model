"""Part I -- three coupled Kuramoto oscillators (all-to-all, K/3): fixed points, stability, bifurcations, locking."""
import numpy as np
from scipy.optimize import fsolve, brentq
from common import *
res = {}
TWO_PI = 2*np.pi

def red(ph, O1, O2, K):
    p1, p2 = ph
    return np.array([O1 + K/3*(-2*np.sin(p1)+np.sin(p2)-np.sin(p1+p2)),
                     O2 + K/3*(-2*np.sin(p2)+np.sin(p1)-np.sin(p1+p2))])
def jac(ph, K):
    p1, p2 = ph
    return K/3*np.array([[-2*np.cos(p1)-np.cos(p1+p2), np.cos(p2)-np.cos(p1+p2)],
                         [np.cos(p1)-np.cos(p1+p2), -2*np.cos(p2)-np.cos(p1+p2)]])
def classify(J):
    ev = np.linalg.eigvals(J); tr, det = np.trace(J), np.linalg.det(J)
    if det < -1e-9: return 'saddle'
    if abs(det) <= 1e-9: return 'degenerate'
    return 'stable' if tr < 0 else 'unstable'            # node/focus with both Re<0 / both Re>0
def fixed_points(O1, O2, K, n=14):
    pts = []
    g = (np.arange(n)+0.37)*TWO_PI/n
    for a in g:
        for b in g:
            sol, info, ier, _ = fsolve(lambda x: red(x, O1, O2, K), [a, b], xtol=1e-13, full_output=True)
            if ier == 1 and np.abs(red(sol, O1, O2, K)).max() < 1e-10:
                s = np.mod(sol, TWO_PI)
                if not any(np.abs(np.angle(np.exp(1j*(s-p)))).max() < 1e-6 for p in pts):
                    pts.append(s)
    return [(p, classify(jac(p, K)), np.linalg.eigvals(jac(p, K))) for p in pts]

# ------------------------------------------------------------------
# (1) diagonal branch for Omega1=Omega2=Omega:  g(phi)=sin phi+sin 2phi = 3 Omega/K
# ------------------------------------------------------------------
g  = lambda p: np.sin(p)+np.sin(2*p)
dg = lambda p: np.cos(p)+2*np.cos(2*p)
c1 = (np.sqrt(33)-1)/8; c2 = (-1-np.sqrt(33))/8
phi_max = np.arccos(c1);  a_max = g(phi_max)               # global max of g
phi_loc = np.arccos(c2);  a_loc = abs(g(phi_loc))          # local extremum (|value|)
res['diag'] = dict(a_max=float(a_max), a_loc=float(a_loc), phi_at_amax=float(phi_max),
                   K_SN1_over_Omega=float(3/a_max), K_PF_over_Omega=3.0, K_SN2_over_Omega=float(3/a_loc),
                   a_max_closed_form=float(np.sqrt(1-(17-np.sqrt(33))/32)*(1+2*c1)))
print(res['diag'])

fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.5))
ph = np.linspace(0, TWO_PI, 1000)
ax = axs[0]
ax.plot(ph, g(ph), color=BLUE)
for a, c, lab in ((0, BLACK, r'$a=0$'), (0.6, LIGHT_BLUE, r'$a=0.6$'), (a_max, RED, r'$a=a_1$')):
    ax.axhline(a, color=c, lw=0.9, ls='--')
ax.set_xlim(0, TWO_PI); ax.set_xticks([0, np.pi, TWO_PI]); ax.set_xticklabels(['0', r'$\pi$', r'$2\pi$'])
ax.set_xlabel(r'$\phi$'); ax.set_ylabel(r'$g(\phi)=\sin\phi+\sin2\phi$'); panel(ax, '(a)')
ax.text(6.3, 0.05, r'$a=0$', color=BLACK, fontsize=7, ha='right', va='bottom'); 
ax.text(6.3, 0.62, r'$a=0.6$', color=LIGHT_BLUE, fontsize=7, ha='right', va='bottom'); ax.text(6.3, a_max+0.04, r'$a=a_1$', color=RED, fontsize=7, ha='right', va='bottom')
ax.set_ylim(-2.0, 2.2)
ax = axs[1]
a = np.linspace(-2.0, 2.0, 4001)
cnt = np.array([np.sum(np.diff(np.sign(g(ph)-aa)) != 0) for aa in a])
ax.step(a, cnt, where='mid', color=BLUE)
for x, c in ((a_loc, LIGHT_BLUE), (a_max, RED), (-a_loc, LIGHT_BLUE), (-a_max, RED)):
    ax.axvline(x, color=c, lw=0.8, ls=':')
ax.set_xlabel(r'$a=3\Omega/K$'); ax.set_ylabel('Number of roots'); ax.set_yticks([0, 1, 2, 3, 4]); panel(ax, '(b)')
ax.text(a_loc, 4.25, r'$a_2$', ha='center', fontsize=7, color=LIGHT_BLUE); ax.text(a_max, 4.25, r'$a_1$', ha='center', fontsize=7, color=RED)
ax.set_ylim(-0.2, 4.7)
ax = axs[2]
ax.plot(ph, -np.cos(ph), color=RED, label=r'$\lambda_\perp/K=-\cos\phi$')
ax.plot(ph, -dg(ph)/3, color=BLUE, label=r'$\lambda_\parallel/K=-\frac{1}{3}g^{\prime}(\phi)$')
ax.axhline(0, color=BLACK, lw=0.7)
for x, lab in ((0, '0'), (2*np.pi/3, r'$\frac{2\pi}{3}$'), (np.pi, r'$\pi$'), (4*np.pi/3, r'$\frac{4\pi}{3}$')):
    ax.plot(x, -np.cos(x), 'ko', ms=3.5, zorder=5)
ax.set_xlim(0, TWO_PI); ax.set_xticks([0, 2*np.pi/3, np.pi, 4*np.pi/3, TWO_PI]); ax.set_xticklabels(['0', r'$\frac{2\pi}{3}$', r'$\pi$', r'$\frac{4\pi}{3}$', r'$2\pi$'])
ax.set_xlabel(r'$\phi$'); ax.set_ylim(-1.15, 1.9); ax.legend(loc='upper center', ncol=1); panel(ax, '(c)')
fig.subplots_adjust(wspace=0.45)
save(fig, 'p1_three_diag')

# ------------------------------------------------------------------
# (2) bifurcation diagram for Omega1=Omega2=1 versus K
# ------------------------------------------------------------------
Om = 1.0
Ks = np.concatenate([np.linspace(1.2, 3.2, 81), np.linspace(3.2, 20, 169)[1:]])
rows = []
for K in Ks:
    for p, typ, ev in fixed_points(Om, Om, K, n=12):
        rows.append((K, p[0], p[1], typ))
rows_arr = np.array([(r[0], r[1], r[2]) for r in rows]); types = np.array([r[3] for r in rows])
counts = {float(K): int(np.sum(rows_arr[:, 0] == K)) for K in Ks}
# numerical locations of count changes
Kc_list = sorted(counts.items()); changes = [(Kc_list[i][0], Kc_list[i][1], Kc_list[i+1][1]) for i in range(len(Kc_list)-1) if Kc_list[i][1] != Kc_list[i+1][1]]
res['diag_counts_changes'] = changes
print('count changes (K, n_before, n_after):', changes)
cmap = {'stable': (RED, 'o', 'stable node'), 'unstable': (BLUE, 's', 'unstable node'), 'saddle': ('k', '^', 'saddle')}
fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.9))
for ax, which in zip(axs, ('phi1', 'diff')):
    for typ, (c, m, lab) in cmap.items():
        sel = types == typ
        y = rows_arr[sel, 1] if which == 'phi1' else np.angle(np.exp(1j*(rows_arr[sel, 1]-rows_arr[sel, 2])))
        yy = np.mod(y, TWO_PI) if which == 'phi1' else y
        ax.scatter(rows_arr[sel, 0], yy, s=4, c=c, marker=m, label=lab, linewidths=0)
    for x, c in ((3/a_max, LIGHT_BLUE), (3.0, BLACK), (3/a_loc, LIGHT_BLUE)):
        ax.axvline(x, color=c, ls=':', lw=1)
    ax.set_xlabel(r'$K/\Omega$')
axs[0].set_ylabel(r'$\phi_1^*$'); axs[0].set_yticks([0, np.pi, TWO_PI]); axs[0].set_yticklabels(['0', r'$\pi$', r'$2\pi$'])
axs[1].set_ylabel(r'$\phi_1^*-\phi_2^*$'); axs[1].set_yticks([-np.pi, -np.pi/2, 0, np.pi/2, np.pi]); axs[1].set_yticklabels([r'$-\pi$', r'$-\frac{\pi}{2}$', '0', r'$\frac{\pi}{2}$', r'$\pi$'])
axs[0].legend(markerscale=2.5, loc='upper right')
for ax, label in zip(axs, 'ab'):
    panel(ax, label, y=1.09)
axs[0].set_xlim(1, 20); axs[1].set_xlim(1, 20)
for ax in axs:
    ax.text(3/a_max, ax.get_ylim()[1], r'$K_{\rm SN1}$', fontsize=7, color=LIGHT_BLUE, ha='center', va='bottom')
    ax.text(3.0+0.15, ax.get_ylim()[1], r'$K_{\rm PF}$', fontsize=7, color=BLACK, ha='left', va='bottom')
    ax.text(3/a_loc, ax.get_ylim()[1], r'$K_{\rm SN2}$', fontsize=7, color=LIGHT_BLUE, ha='center', va='bottom')
fig.subplots_adjust(wspace=0.38)
save(fig, 'p1_three_bif')

# eigenvalue spot-checks at K -> large (report's K = infinity points)
chk = {}
for name, p in (('(0,0)', (0, 0)), ('(2pi/3,2pi/3)', (2*np.pi/3,)*2), ('(pi,pi)', (np.pi, np.pi)), ('(4pi/3,4pi/3)', (4*np.pi/3,)*2),
                ('(0,pi)', (0, np.pi)), ('(pi,0)', (np.pi, 0))):
    J = jac(np.array(p), 1.0)
    chk[name] = dict(det=float(np.linalg.det(J)), tr=float(np.trace(J)), eig=[float(e.real) for e in np.sort(np.linalg.eigvals(J))],
                     J_offdiag=float(J[0, 1]), type=classify(J))
res['K_inf_points_K1'] = chk
print(chk)

# ------------------------------------------------------------------
# (3) phase portraits (streamplots) for Omega1=Omega2=1
# ------------------------------------------------------------------
fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.1))
xg = np.linspace(0, TWO_PI, 160); X, Y = np.meshgrid(xg, xg)
for ax, K, lab in zip(axs, (30.0, 6.0, 2.5, 1.4), ('(a)', '(b)', '(c)', '(d)')):
    U = Om + K/3*(-2*np.sin(X)+np.sin(Y)-np.sin(X+Y)); V = Om + K/3*(-2*np.sin(Y)+np.sin(X)-np.sin(X+Y))
    ax.streamplot(X, Y, U, V, color='#8C9DB7', density=1.1, linewidth=0.6, arrowsize=0.6)
    for p, typ, ev in fixed_points(Om, Om, K, n=12):
        c, m, _ = cmap[typ]; ax.plot(p[0], p[1], m, color=c, ms=4.5, mec='k', mew=0.4, zorder=5)
    ax.set_xlim(0, TWO_PI); ax.set_ylim(0, TWO_PI); ax.set_aspect('equal'); ax.grid(False)
    ax.set_xticks([0, np.pi, TWO_PI]); ax.set_xticklabels(['0', r'$\pi$', r'$2\pi$']); ax.set_yticks([0, np.pi, TWO_PI]); ax.set_yticklabels(['0', r'$\pi$', r'$2\pi$'])
    panel(ax, lab)
    ax.set_xlabel(r'$\phi_1$'); ax.set_title(r'$K/\Omega=%g$' % K, fontsize=10.5)
axs[0].set_ylabel(r'$\phi_2$')
for ax in axs[1:]: ax.set_yticklabels([])
save(fig, 'p1_three_portraits')

# ------------------------------------------------------------------
# (4) Omega1 = -Omega2 = Omega
# ------------------------------------------------------------------
Ks2 = np.concatenate([np.linspace(0.7, 4.2, 141), np.linspace(4.2, 14, 120)[1:]])
rows2 = []
for K in Ks2:
    for p, typ, ev in fixed_points(1.0, -1.0, K, n=14):
        rows2.append((K, p[0], p[1], typ))
r2 = np.array([(r[0], r[1], r[2]) for r in rows2]); t2 = np.array([r[3] for r in rows2])
cnt2 = {float(K): (int(np.sum(r2[:, 0] == K)), int(np.sum((r2[:, 0] == K) & (t2 == 'stable')))) for K in Ks2}
ch2 = sorted(cnt2.items()); changes2 = [(ch2[i][0], ch2[i][1], ch2[i+1][1]) for i in range(len(ch2)-1) if ch2[i][1] != ch2[i+1][1]]
res['mirror_changes'] = changes2
print('mirror case, (K, (n,n_stable) before, after):'); [print('  ', c) for c in changes2]
fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.9))
for ax, which in zip(axs, ('phi1', 'phi2')):
    for typ, (c, m, lab) in cmap.items():
        sel = t2 == typ
        ax.scatter(r2[sel, 0], np.mod(r2[sel, 1 if which == 'phi1' else 2], TWO_PI), s=4, c=c, marker=m, label=lab, linewidths=0)
    ax.set_xlabel(r'$K/\Omega$'); ax.set_yticks([0, np.pi, TWO_PI]); ax.set_yticklabels(['0', r'$\pi$', r'$2\pi$'])
    for x in (1.0, 4.0): ax.axvline(x, color=LIGHT_BLUE, ls=':', lw=1)
Kk = np.linspace(1.0, 14, 300)
for ax, sgn in zip(axs, (1, -1)):
    ax.plot(Kk, np.mod(sgn*np.arcsin(1/Kk), TWO_PI), color='#999999', lw=0.7)
axs[0].set_ylabel(r'$\phi_1^*$'); axs[1].set_ylabel(r'$\phi_2^*$'); axs[1].legend(markerscale=2.5, loc='lower left'); panel(axs[0], '(a)'); panel(axs[1], '(b)')
for ax in axs:
    ax.set_ylim(-0.3, 7.0)
    ax.text(1.0, 6.45, r'$K=\Omega$', fontsize=7, color=LIGHT_BLUE, ha='left', va='bottom'); ax.text(4.0, 6.45, r'$K=4\Omega$', fontsize=7, color=LIGHT_BLUE, ha='left', va='bottom')
fig.subplots_adjust(wspace=0.35)
save(fig, 'p1_three_mirror')

# global locking threshold (largest K with a stable fixed point) for arbitrary (O1,O2)
def has_stable(O1, O2, K):
    return any(t == 'stable' for _, t, _ in fixed_points(O1, O2, K, n=10))
def Kc_lock(O1, O2, Kmax=60.0):
    lo, hi = 0.0, Kmax
    # coarse scan downward for robustness
    grid = np.linspace(Kmax, 0.05, 240)
    prev = None
    for K in grid:
        s = has_stable(O1, O2, K)
        if not s:
            return brentq(lambda k: 1.0 if has_stable(O1, O2, k) else -1.0, K, prev, xtol=1e-6) if prev else K
        prev = K
    return 0.0
def Kc_bisect(O1, O2, lo, hi, tol=1e-7):
    # lo: no stable FP, hi: stable FP exists
    while hi-lo > tol:
        mid = 0.5*(lo+hi)
        if has_stable(O1, O2, mid): hi = mid
        else: lo = mid
    return 0.5*(lo+hi)
Kc = {}
for name, w in (('equal_-3_0_3', (-3.0, 0.0, 3.0)), ('-3_-1.2_-0.6', (-3.0, -1.2, -0.6)), ('-3_0_2.7', (-3.0, 0.0, 2.7))):
    O1, O2 = w[1]-w[0], w[2]-w[1]
    lo = 0.05; hi = 40.0
    assert has_stable(O1, O2, hi) and not has_stable(O1, O2, lo)
    # make sure monotone: scan
    ks = np.linspace(0.05, 40, 400); st = np.array([has_stable(O1, O2, k) for k in ks])
    idx = np.where(~st)[0].max()
    Kc[name] = float(Kc_bisect(O1, O2, ks[idx], ks[idx+1]))
res['Kc_global'] = Kc
print('global locking thresholds', Kc, ' | analytic equal spacing:', 3*3/a_max)

# ------------------------------------------------------------------
# (5) mean frequencies vs K (frequency-splitting diagrams), three frequency sets
# ------------------------------------------------------------------
def make_rhs(w, Ks):
    w = np.asarray(w)[:, None]
    def f(th, t):
        c, s = np.cos(th), np.sin(th)
        # sum_j sin(th_j - th_i) = Im( conj(e_i) sum_j e_j )
        S = np.sum(np.exp(1j*th), axis=0)
        z = np.exp(-1j*th)*S
        return w + Ks/3*np.imag(z)
    return f
sets = [(-3.0, -1.2, -0.6), (-3.0, 0.0, 3.0), (-3.0, 0.0, 2.7)]
Kscan = np.linspace(0.0, 10.0, 101)
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.6), sharey=False)
freqres = {}
for ax, w, lab, key in zip(axs, sets, ('(a)', '(b)', '(c)'), ('-3_-1.2_-0.6', 'equal_-3_0_3', '-3_0_2.7')):
    f = make_rhs(w, Kscan)
    th0 = np.array([[0.0]*len(Kscan), [2.0]*len(Kscan), [4.0]*len(Kscan)])
    dt = 0.02; Tb, Te = 150.0, 1650.0
    y = rk4(f, th0, 0, Tb, dt); yb = y.copy(); y = rk4(f, y, Tb, Te, dt)
    m = (y-yb)/(Te-Tb)
    for i, (color, marker) in enumerate(zip((BLUE, BLACK, RED), SERIES_MARKERS)):
        ax.plot(Kscan, m[i], marker, color=color, ls='none', ms=2.4, label=r'$\langle\dot\theta_%d\rangle$' % (i+1))
    ax.axhline(np.mean(w), color=BLACK, lw=0.7, ls='--')
    ax.axvline(Kc[key], color=LIGHT_BLUE, ls=':', lw=1.2)
    ax.set_xlabel(r'$K$'); ax.set_title(r'$\omega_i=\{%g,%g,%g\}$' % w, fontsize=10.5); panel(ax, lab, y=1.12)
    # first K at which all three coincide (spread < 5e-3) and first K at which two coincide
    spread = m.max(axis=0)-m.min(axis=0)
    Kall = Kscan[np.argmax(spread < 5e-3)] if np.any(spread < 5e-3) else None
    pair = [(Kscan[np.argmax(np.abs(m[i]-m[j]) < 5e-3)] if np.any(np.abs(m[i]-m[j]) < 5e-3) else None) for i, j in ((0, 1), (1, 2), (0, 2))]
    freqres[key] = dict(omegas=w, K_all_lock_sim_first=float(Kall) if Kall is not None else None, K_pair_first=[float(p) if p is not None else None for p in pair],
                        locked_freq_sim=float(m[:, -1].mean()), mean_omega=float(np.mean(w)), max_spread_above=float((m.max(axis=0)-m.min(axis=0))[Kscan > Kc[key]+0.3].max()),
                        min_spread_below=float((m.max(axis=0)-m.min(axis=0))[Kscan < Kc[key]-0.3].min()))
axs[0].set_ylabel(r'$\langle\dot\theta_i\rangle$')
handles, labels = axs[2].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncols=3, bbox_to_anchor=(0.5, -0.13))
fig.subplots_adjust(wspace=0.35)
save(fig, 'p1_three_splitting')
res['splitting_sim'] = freqres
print(freqres)

# ------------------------------------------------------------------
# (6) phase locking time series: omega = {1.0, 0.5, 0.2}, K = 3 ; theta1=0, theta3=pi, theta2 varied
# ------------------------------------------------------------------
w = np.array([1.0, 0.5, 0.2]); K = 3.0
O1, O2 = w[1]-w[0], w[2]-w[1]
fps = fixed_points(O1, O2, K, n=14)
stab = [p for p, t, _ in fps if t == 'stable']
res['lock_ts'] = dict(K=K, O1=O1, O2=O2, n_fp=len(fps), types=[t for _, t, _ in fps], stable_fp=[list(map(float, p)) for p in stab])
print('3-osc locking run: fixed points', [(np.round(p, 4).tolist(), t) for p, t, _ in fps])
th2s = [np.pi/8, np.pi/6, np.pi/3, np.pi/2, 2*np.pi/3, 6*np.pi/7]
f1 = lambda th, t: (w[:, None] + K/3*np.imag(np.exp(-1j*th)*np.sum(np.exp(1j*th), axis=0)))
th0 = np.array([np.zeros(6), th2s, np.full(6, np.pi)])
t, y = rk4(f1, th0, 0, 40, 0.005, record=True, every=10)
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.5))
wbar = w.mean()
for k in range(6):
    axs[0].plot(t, y[:, 0, k]-wbar*t, color=BLUE, lw=0.8); axs[0].plot(t, y[:, 1, k]-wbar*t, color=BLACK, ls='-.', lw=0.8); axs[0].plot(t, y[:, 2, k]-wbar*t, color=RED, ls='--', lw=0.8)
axs[0].plot([], [], color=BLUE, label=r'$\theta_1$'); axs[0].plot([], [], color=BLACK, ls='-.', label=r'$\theta_2$'); axs[0].plot([], [], color=RED, ls='--', label=r'$\theta_3$')
axs[0].legend(); axs[0].set_xlabel(r'$t$'); axs[0].set_ylabel(r'$\theta_i-\bar\omega t$'); axs[0].set_xlim(0, 15); panel(axs[0], '(a)')
for k in range(6):
    p1 = y[:, 1, k]-y[:, 0, k]; p2 = y[:, 2, k]-y[:, 1, k]
    axs[1].plot(t, p1, color=SERIES_COLORS[k], ls=SERIES_LINES[k], lw=0.9); axs[2].plot(t, p2, color=SERIES_COLORS[k], ls=SERIES_LINES[k], lw=0.9)
if stab:
    # lift the stable fixed point onto the branch the trajectories converge to
    p1f = y[-1, 1, 0]-y[-1, 0, 0]; p2f = y[-1, 2, 0]-y[-1, 1, 0]
    ref = np.array([p1f, p2f]); sp_ = stab[0]
    sp_ = ref + np.angle(np.exp(1j*(sp_-ref)))
    axs[1].axhline(sp_[0], color=BLACK, ls='--', lw=1); axs[2].axhline(sp_[1], color=BLACK, ls='--', lw=1)
    res['lock_ts']['final_phi'] = [float(p1f), float(p2f)]; res['lock_ts']['pred_phi'] = [float(sp_[0]), float(sp_[1])]
    res['lock_ts']['max_dev_final_all_ICs'] = float(max(np.abs((y[-1, 1, :]-y[-1, 0, :])-sp_[0]).max(), np.abs((y[-1, 2, :]-y[-1, 1, :])-sp_[1]).max()))
    res['lock_ts']['common_freq_sim'] = float(f1(y[-1], 0)[:, 0].mean()); res['lock_ts']['common_freq_theory'] = float(w.mean())
axs[1].set_xlabel(r'$t$'); axs[1].set_xlim(0, 15); axs[1].set_ylabel(r'$\phi_1=\theta_2-\theta_1$'); panel(axs[1], '(b)')
axs[2].set_xlabel(r'$t$'); axs[2].set_xlim(0, 15); axs[2].set_ylabel(r'$\phi_2=\theta_3-\theta_2$'); panel(axs[2], '(c)')
fig.subplots_adjust(wspace=0.5)
save(fig, 'p1_three_locking')
print(res['lock_ts'])
dump('p1_three', res)
