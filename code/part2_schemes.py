"""Part II -- comparison of the three SDE schemes: unit tests, trajectories, strong/weak convergence, finite-size fluctuations."""
import numpy as np
from scipy.special import ive
from common import *
from sde import *
res = {}
rng0 = np.random.default_rng(2023)

# ---------- unit tests of the analytic ingredients ----------
N = 7; phi = rng0.uniform(0, 2*np.pi, N); w = rng0.normal(size=N); k = 1.7; v = rng0.normal(size=N)
F = lambda p: drift(p, w, k)
h = 1e-5
Jnum = np.array([(F(phi+h*np.eye(N)[j])-F(phi-h*np.eye(N)[j]))/(2*h) for j in range(N)]).T
sec = np.array([np.sum([(F(phi+h*np.eye(N)[j])-2*F(phi)+F(phi-h*np.eye(N)[j]))/h**2 for j in range(N)], axis=0)])[0]
res['unit_tests'] = dict(Jv_maxerr=float(np.abs(Jnum@v - Jv(phi, v, k)).max()), second_deriv_identity_maxerr=float(np.abs(sec + 2*(F(phi)-w)).max()))
print(res['unit_tests'])

# ---------- (A) strong convergence ----------
def run_scheme(name, phi0, w, k, T, dt, dWs, dZs):
    p = phi0.copy(); st = SCHEMES[name]
    for n in range(dWs.shape[0]):
        p = st(p, w, k, T, dt, dWs[n], dZs[n])
    return p
P, N, k, T, t_end, dtf = 300, 10, 2.0, 1.0, 2.56, 0.00125
nf = int(round(t_end/dtf)); w = rng0.normal(size=N); phi0 = rng0.uniform(0, 2*np.pi, (P, N))
dW, dZ = increments(rng0, dtf, (nf, P, N))
ref = run_scheme('Taylor 3/2', phi0, w, k, T, dtf, dW, dZ)
ms = [128, 64, 32, 16, 8]; dts = [m*dtf for m in ms]
err = {n: [] for n in SCHEMES}
for m in ms:
    Wb = dW.reshape(nf//m, m, P, N); Zb = dZ.reshape(nf//m, m, P, N)
    dWc = Wb.sum(1); dZc = (Zb + (np.cumsum(Wb, axis=1)-Wb)*dtf).sum(1)
    for name in SCHEMES:
        p = run_scheme(name, phi0, w, k, T, m*dtf, dWc, dZc)
        err[name].append(float(np.sqrt(np.mean((p-ref)**2))))
slopes = {n: float(np.polyfit(np.log(dts), np.log(err[n]), 1)[0]) for n in SCHEMES}
res['strong'] = dict(dts=dts, err=err, slopes=slopes, P=P, N=N, k=k, T=T, t_end=t_end, dt_ref=dtf)
print('strong slopes', slopes, err)
# (second variant: slope restricted to the 3 smallest steps)
res['strong']['slopes_fine3'] = {n: float(np.polyfit(np.log(dts[-3:]), np.log(err[n][-3:]), 1)[0]) for n in SCHEMES}

# ---------- (B) weak error of the invariant measure (single particle in a fixed sine potential) ----------
a, Tn = 2.0, 1.0; D = Tn**2/2; kap = a/D
exact_c1 = float(ive(1, kap)/ive(0, kap)); exact_c2 = float(ive(2, kap)/ive(0, kap))
npart = 4_000_000; t_w = 6.0
def weak_run(name, dt, seed):
    r = np.random.default_rng(seed)
    ph = r.vonmises(0.0, kap, npart)
    for n in range(int(round(t_w/dt))):
        x1 = r.standard_normal(npart); dWn = np.sqrt(dt)*x1
        f = -a*np.sin(ph)
        if name == 'Euler':
            ph = ph + f*dt + Tn*dWn
        elif name == 'Heun':
            pr = ph + f*dt + Tn*dWn
            ph = ph + 0.5*(f - a*np.sin(pr))*dt + Tn*dWn
        else:
            x2 = r.standard_normal(npart); dZn = dt**1.5*(0.5*x1 + x2/(2*np.sqrt(3)))
            fp = -a*np.cos(ph); fpp = a*np.sin(ph)
            ph = ph + f*dt + Tn*dWn + 0.5*dt**2*(f*fp + 0.5*Tn**2*fpp) + fp*Tn*dZn
    c1 = np.cos(ph); c2 = np.cos(2*ph)
    return c1.mean(), c1.std()/np.sqrt(npart), c2.mean(), c2.std()/np.sqrt(npart)
wdts = [0.4, 0.2, 0.1, 0.05]
weak = {n: [] for n in SCHEMES}
for n in SCHEMES:
    for i, dt in enumerate(wdts):
        weak[n].append(weak_run(n, dt, 100*i+len(n)))
res['weak'] = dict(dts=wdts, exact_cos=exact_c1, exact_cos2=exact_c2, a=a, T=Tn, npart=npart,
                   err_cos={n: [abs(x[0]-exact_c1) for x in weak[n]] for n in SCHEMES}, se_cos={n: [x[1] for x in weak[n]] for n in SCHEMES},
                   err_cos2={n: [abs(x[2]-exact_c2) for x in weak[n]] for n in SCHEMES}, se_cos2={n: [x[3] for x in weak[n]] for n in SCHEMES})
print('weak', res['weak'])

fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.7))
mk = {'Euler': ('o', RED), 'Heun': ('s', BLUE), 'Taylor 3/2': ('^', BLACK)}
ax = axs[0]
for n in SCHEMES:
    ax.loglog(dts, err[n], mk[n][0]+'-', color=mk[n][1], ms=4, label=r'%s (slope %.2f)' % (n, slopes[n]))
xx = np.array([dts[-1], dts[0]]); ax.loglog(xx, 0.35*err['Euler'][-1]/dts[-1]*xx, ':', color=BLACK, lw=0.8, label=r'guide $\propto\Delta t$'); ax.loglog(xx, 0.35*err['Taylor 3/2'][-1]/dts[-1]**1.5*xx**1.5, '--', color=BLACK, lw=0.8, label=r'guide $\propto\Delta t^{3/2}$')
ax.set_xlabel(r'$\Delta t$'); ax.set_ylabel('RMS phase error'); panel(ax, '(a)')
handles, labels = ax.get_legend_handles_labels()
legend_order = [0, 3, 1, 4, 2]
fig.legend([handles[i] for i in legend_order], [labels[i] for i in legend_order],
           loc='upper center', bbox_to_anchor=(0.5, -0.11), ncols=3)
ax = axs[1]
for n in SCHEMES:
    e = np.array(res['weak']['err_cos'][n]); s = np.array(res['weak']['se_cos'][n])
    ax.errorbar(wdts, np.maximum(e, 1e-5), yerr=2*s, fmt=mk[n][0]+'-', color=mk[n][1], ms=4, capsize=2, label=n)
ax.set_xscale('log'); ax.set_yscale('log'); ax.axhline(2*max(max(res['weak']['se_cos'][n]) for n in SCHEMES), color=GREY, ls=':', lw=0.8)
ax.text(0.39, 2.4*max(max(res['weak']['se_cos'][n]) for n in SCHEMES),
        'Statistical floor', color=GREY, fontsize=8, ha='right', va='bottom')
ax.set_xticks(wdts); ax.set_xticklabels([str(x) for x in wdts]); ax.minorticks_off()
ax.set_xlabel(r'$\Delta t$'); ax.set_ylabel(r'$|\langle\cos\phi\rangle_{\Delta t}-\langle\cos\phi\rangle_{\rm exact}|$'); panel(ax, '(b)')
xx = np.array([wdts[-1], wdts[0]]); ax.loglog(xx, 0.7*np.array(res['weak']['err_cos']['Euler'])[-1]/wdts[-1]*xx, ':', color=BLACK, lw=0.8); ax.loglog(xx, 0.7*np.array(res['weak']['err_cos']['Heun'])[-1]/wdts[-1]**2*xx**2, '--', color=BLACK, lw=0.8)
for axis, steps in zip(axs, (dts, wdts)):
    axis.set_xticks(steps, labels=[f'{step:g}' for step in steps])
    axis.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
fig.subplots_adjust(wspace=0.4)
save(fig, 'p2_convergence')

# ---------- (C) trajectories, identical oscillators, common random numbers ----------
Tn = 1.0; D = Tn**2/2; dt = 0.01; t_end = 30.0; nst = int(round(t_end/dt))
traj = {}
fig, axs = plt.subplots(2, 3, figsize=(7.0, 3.9), sharex=True)
stats = []
for row, k in enumerate((2.0, 5.0)):
    rs = r_star_identical(k, D)
    for col, N in enumerate((100, 1000, 2000)):
        r = np.random.default_rng(10*N+int(k)); phi0 = r.uniform(0, 2*np.pi, N); w0 = np.zeros(N)
        dW, dZ = increments(r, dt, (nst, N))
        out = {}
        for n, st in SCHEMES.items():
            p = phi0.copy(); rr = np.empty(nst+1); rr[0] = np.abs(np.mean(np.exp(1j*p)))
            for i in range(nst):
                p = st(p, w0, k, Tn, dt, dW[i], dZ[i]); rr[i+1] = np.abs(np.mean(np.exp(1j*p)))
            out[n] = rr
        t = np.arange(nst+1)*dt; ax = axs[row, col]
        for n in SCHEMES: ax.plot(t, out[n], color=mk[n][1], lw=1.0, ls={'Euler': ':', 'Heun': '--', 'Taylor 3/2': '-'}[n], label=n)
        ax.axhline(rs, color=BLACK, lw=0.7, ls='-.'); ax.set_ylim(0, 1.05)
        ax.set_title(r'$N=%d$, $k=%g$' % (N, k), fontsize=10.5)
        panel(ax, 'abcdef'[3 * row + col])
        win = t >= 20
        rec = dict(N=N, k=k, r_star=rs)
        for n in SCHEMES: rec[n] = dict(mean=float(out[n][win].mean()), std=float(out[n][win].std()))
        rec['max_scheme_diff_E_T'] = float(np.abs(out['Euler']-out['Taylor 3/2']).max()); rec['max_scheme_diff_H_T'] = float(np.abs(out['Heun']-out['Taylor 3/2']).max())
        # time at which r first exceeds 0.5 r*
        rec['t_half'] = {n: float(t[np.argmax(out[n] > 0.5*rs)]) for n in SCHEMES}
        stats.append(rec)
for ax in axs[1]: ax.set_xlabel(r'$t$')
for ax in axs[:, 0]: ax.set_ylabel(r'$r(t)$')
axs[1, 2].legend(loc='lower right')
fig.subplots_adjust(hspace=0.35, wspace=0.32)
save(fig, 'p2_traj')
res['traj'] = stats
for s in stats: print({k_: (v if not isinstance(v, dict) else {a_: round(b_, 5) for a_, b_ in v.items()}) for k_, v in s.items()})

# ---------- (D) exponential growth rate and finite-size fluctuations ----------
def growth_rate(k, Tn, N=60000, dt=0.02, seed=3):
    D = Tn**2/2; r = np.random.default_rng(seed); p = r.uniform(0, 2*np.pi, N); w0 = np.zeros(N)
    ts, rs = [], []
    for i in range(int(40/dt)):
        dW, dZ = increments(r, dt, (N,)); p = step_taylor(p, w0, k, Tn, dt, dW, dZ)
        if i % 5 == 0: ts.append((i+1)*dt); rs.append(np.abs(np.mean(np.exp(1j*p))))
    ts, rs = np.array(ts), np.array(rs); rstar = r_star_identical(k, D)
    sel = (rs > 0.04) & (rs < 0.12)
    if sel.sum() < 5: return np.nan
    return float(np.polyfit(ts[sel], np.log(rs[sel]), 1)[0])
gr = []
for k, Tn_ in ((2.0, 0.0), (2.0, 1.0), (3.0, 1.0), (4.0, 1.0)):
    gr.append(dict(k=k, T=Tn_, D=Tn_**2/2, rate_sim=growth_rate(k, Tn_), rate_theory=k/2-Tn_**2/2))
res['growth'] = gr; print(gr)

Ns = [50, 100, 200, 500, 1000, 2000, 5000, 10000]; k = 2.0; Tn = 1.0; dt = 0.02; D = Tn**2/2
sd, mn = [], []
for N in Ns:
    r = np.random.default_rng(N); p = r.uniform(0, 2*np.pi, N); w0 = np.zeros(N); rr = []
    for i in range(int(120/dt)):
        dW, dZ = increments(r, dt, (N,)); p = step_taylor(p, w0, k, Tn, dt, dW, dZ)
        if i*dt > 30: rr.append(np.abs(np.mean(np.exp(1j*p))))
    sd.append(float(np.std(rr))); mn.append(float(np.mean(rr)))
sl = float(np.polyfit(np.log(Ns), np.log(sd), 1)[0])
res['fluct'] = dict(N=Ns, std=sd, mean=mn, slope=sl, r_star=r_star_identical(k, D))
print(res['fluct'])
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.5))
axs[0].loglog(Ns, sd, 'o-', color=BLUE, ms=4); axs[0].loglog(Ns, sd[0]*np.sqrt(Ns[0]/np.array(Ns)), 'k:', lw=0.9, label=r'$\propto N^{-1/2}$')
axs[0].set_xlabel(r'$N$'); axs[0].set_ylabel(r'Stationary std. dev. of $r(t)$'); axs[0].legend(); panel(axs[0], '(a)')
axs[1].semilogx(Ns, mn, 'o-', color=BLUE, ms=4); axs[1].axhline(res['fluct']['r_star'], color=BLACK, ls='-.', lw=0.8)
axs[1].set_xlabel(r'$N$'); axs[1].set_ylabel(r'$\langle r\rangle$'); panel(axs[1], '(b)')
axs[1].text(60, res['fluct']['r_star']+0.003, r'$r_\star=%.3f$ (exact, $N\to\infty$)' % res['fluct']['r_star'], fontsize=7)
fig.subplots_adjust(wspace=0.42)
save(fig, 'p2_fluct')
dump('p2_schemes', res)
