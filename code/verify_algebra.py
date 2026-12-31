"""Numerical verification (random points, central differences) of the analytic steps in Parts I and II."""
import numpy as np
rng = np.random.default_rng(1)
sin, cos = np.sin, np.cos
def maxerr(fun, n=200):
    return max(fun() for _ in range(n))

# ---------- three oscillators ----------
def full_rhs(th, w, K):
    d = np.zeros(3)
    for i in range(3):
        d[i] = w[i] + K/3*sum(sin(th[j]-th[i]) for j in range(3) if j != i)
    return d
def red_rhs(ph, O, K):
    p1, p2 = ph
    return np.array([O[0] + K/3*(-2*sin(p1)+sin(p2)-sin(p1+p2)),
                     O[1] + K/3*(-2*sin(p2)+sin(p1)-sin(p1+p2))])
def red_jac_printed(ph, K):
    p1, p2 = ph
    return K/3*np.array([[-2*cos(p1)-cos(p1+p2), cos(p2)-cos(p1+p2)],
                         [cos(p1)-cos(p1+p2), -2*cos(p2)-cos(p1+p2)]])
def num_jac(F, x, h=1e-6):
    n = len(x); J = np.zeros((n, n))
    for j in range(n):
        e = np.zeros(n); e[j] = h
        J[:, j] = (F(x+e)-F(x-e))/(2*h)
    return J

def chk_reduced():
    th = rng.uniform(0, 2*np.pi, 3); w = rng.normal(size=3); K = rng.uniform(.5, 5)
    d = full_rhs(th, w, K)
    ph = np.array([th[1]-th[0], th[2]-th[1]]); O = np.array([w[1]-w[0], w[2]-w[1]])
    return np.abs(np.array([d[1]-d[0], d[2]-d[1]]) - red_rhs(ph, O, K)).max()
def chk_jac():
    ph = rng.uniform(0, 2*np.pi, 2); O = rng.normal(size=2); K = rng.uniform(.5, 5)
    return np.abs(num_jac(lambda x: red_rhs(x, O, K), ph) - red_jac_printed(ph, K)).max()
print('reduced equations correct          : max err = %.2e' % maxerr(chk_reduced))
print('Jacobian as printed correct         : max err = %.2e' % maxerr(chk_jac))

# difference of the two stationarity conditions: f - g = (O1-O2) + K (sin p1 - sin p2)
def chk_diff():
    ph = rng.uniform(0, 2*np.pi, 2); O = rng.normal(size=2); K = rng.uniform(.5, 5)
    f = red_rhs(ph, O, K)
    return abs((f[0]-f[1]) - (O[0]-O[1] + K*(sin(ph[1])-sin(ph[0]))))
print('f-g = (O1-O2)+K(sin p2 - sin p1)    : max err = %.2e   => sin p2 - sin p1 = (O2-O1)/K' % maxerr(chk_diff))

# diagonal branch
def chk_diag():
    ph = rng.uniform(0, 2*np.pi); Om = rng.normal(); K = rng.uniform(.5, 5)
    f = red_rhs([ph, ph], [Om, Om], K)
    e1 = abs(f[0] - (Om - K/3*(sin(ph)+sin(2*ph))))
    ev = np.sort(np.linalg.eigvalsh(red_jac_printed([ph, ph], K)))
    ex = np.sort([-K*cos(ph), -K/3*(cos(ph)+2*cos(2*ph))])
    return max(e1, np.abs(ev-ex).max())
print('diagonal: f = Om - (K/3)(sin+sin2), eigenvalues -K cos(phi) and -(K/3)(cos+2cos2phi): max err = %.2e' % maxerr(chk_diag))

# critical values of g(phi)=sin phi+sin 2phi
for c in [(np.sqrt(33)-1)/8, (-1-np.sqrt(33))/8]:
    s = np.sqrt(1-c*c)
    print('  cos(phi)=%+.6f : g(+)=%+.6f  g(-)=%+.6f' % (c, s+2*s*c, -s-2*s*c))
print('  1.7605 vs 44/25 = 1.76 ; local extremum 0.3690 vs report 0.3709')

# off-diagonal (a, pi-a): det J = -K^2 cos^2(a)/3 ; tr J = 2K/3 (1 - ... )
def chk_off():
    a = rng.uniform(0, 2*np.pi); K = rng.uniform(.5, 5)
    J = red_jac_printed([a, np.pi-a], K)
    return max(abs(np.linalg.det(J) + K*K*cos(a)**2/3), abs(np.trace(J) - 2*K/3))
print('off-diagonal (a,pi-a): det = -K^2 cos^2(a)/3, tr = 2K/3 : max err = %.2e' % maxerr(chk_off))
def chk_mirror():
    a = rng.uniform(0, 2*np.pi); K = rng.uniform(.5, 5)
    J = red_jac_printed([a, -a], K); ev = np.sort(np.linalg.eigvalsh(J))
    ex = np.sort([-K*cos(a), -K/3*(cos(a)+2)])
    return np.abs(ev-ex).max()
print('mirror (a,-a): eigenvalues -K cos a, -(K/3)(cos a+2) : max err = %.2e' % maxerr(chk_mirror))

# ---------- two oscillators ----------
def chk_rdot():
    r = rng.uniform(.05, .95); k = rng.uniform(.5, 4); dw = rng.uniform(.1, 2)
    rd = lambda r: -0.5*dw*np.sqrt(1-r*r) + k*r*(1-r*r)
    h = 1e-6; Vpp = -(rd(r+h)-rd(r-h))/(2*h)
    printed = dw*r/(2*np.sqrt(1-r*r)) - k + 3*k*r*r
    right = -dw*r/(2*np.sqrt(1-r*r)) - k + 3*k*r*r
    return abs(Vpp-right), abs(Vpp-printed)
e = np.array([chk_rdot() for _ in range(100)]).max(axis=0)
print("V''(r): correct form has -dw r/(2 sqrt(1-r^2)) : err %.2e ; printed (+) form err %.2e (sign error)" % tuple(e))
# at r*: dw = 2 k r sqrt(1-r^2) -> V'' = k(2r^2-1)
for r in (0.6, 0.8, 0.95):
    k = 1.7; dw = 2*k*r*np.sqrt(1-r*r)
    print('  r*=%.2f : V\'\'= %+.5f ; k(2r^2-1) = %+.5f ; printed-sign gives k(4r^2-1)= %+.5f' %
          (r, -dw*r/(2*np.sqrt(1-r*r))-k+3*k*r*r, k*(2*r*r-1), k*(4*r*r-1)))

# ---------- Part II: Hamiltonian -> Kuramoto ----------
N = 4
def H_qp(q, p, om, k0, sgn):
    h = np.sum(om*(q*q+p*p)/2)
    for i in range(N):
        for j in range(N):
            h += sgn*k0/(4*N)*(q[i]*p[j]-q[j]*p[i])*(q[i]**2+p[i]**2-q[j]**2-p[j]**2)
    return h
def H_aa(I, ph, om, k0, s):   # sum w I + s (k0/N) sum sqrt(IiIj)(Ii-Ij) sin(phi_j - phi_i)
    h = np.sum(om*I)
    for i in range(N):
        for j in range(N):
            h += s*k0/N*np.sqrt(I[i]*I[j])*(I[i]-I[j])*sin(ph[j]-ph[i])
    return h
I = rng.uniform(.5, 2, N); ph = rng.uniform(0, 2*np.pi, N); om = rng.normal(size=N); k0 = .7
q, p = np.sqrt(2*I)*sin(ph), np.sqrt(2*I)*cos(ph)
print('\nH(q,p) with the SIGN PRINTED in the report equals  H\'(I,phi) with s=-1 (i.e. -k0/N ... sin(phi_j-phi_i)) ? ',
      np.isclose(H_qp(q, p, om, k0, +1), H_aa(I, ph, om, k0, -1)))
print('   ...and with s=+1 ? ', np.isclose(H_qp(q, p, om, k0, +1), H_aa(I, ph, om, k0, +1)),
      ' (the report prints "-k0/N sum ... sin(phi_j-phi_i)")')
# Hamilton's equations from H'_s
def eom(I, ph, s, h=1e-6):
    dI = np.zeros(N); dph = np.zeros(N)
    for i in range(N):
        e = np.zeros(N); e[i] = h
        dph[i] = (H_aa(I+e, ph, om, k0, s)-H_aa(I-e, ph, om, k0, s))/(2*h)
        dI[i] = -(H_aa(I, ph+e, om, k0, s)-H_aa(I, ph-e, om, k0, s))/(2*h)
    return dI, dph
for s in (-1, +1):
    dI, dph = eom(I, ph, s)
    printed_I = np.array([-(2*k0/N)*sum(np.sqrt(I[j]*I[i])*(I[j]-I[i])*cos(ph[j]-ph[i]) for j in range(N)) for i in range(N)])
    printed_phi = np.array([om[i] + k0/N*sum(2*np.sqrt(I[i]*I[j])*sin(ph[j]-ph[i]) + np.sqrt(I[j]/I[i])*(I[j]-I[i])*sin(ph[j]-ph[i]) for j in range(N)) for i in range(N)])
    mine_phi = np.array([om[i] + k0/N*sum(-2*np.sqrt(I[i]*I[j])*sin(ph[j]-ph[i]) + np.sqrt(I[j]/I[i])*(I[j]-I[i])*sin(ph[j]-ph[i]) for j in range(N)) for i in range(N)])
    corr_phi = np.array([om[i] + k0/N*sum((2*np.sqrt(I[i]*I[j]) + np.sqrt(I[j]/I[i])*(I[i]-I[j]))*sin(ph[j]-ph[i]) for j in range(N)) for i in range(N)])
    print('H\' with s=%+d: I_dot = printed? %s | I_dot = -printed? %s | phi_dot = printed? %s | phi_dot = corrected form [2sqrt(IiIj) + sqrt(Ij/Ii)(Ii-Ij)]? %s' % (
        s, np.allclose(dI, printed_I), np.allclose(dI, -printed_I), np.allclose(dph, printed_phi), np.allclose(dph, corr_phi)))
# equal actions: attractive Kuramoto?
I0 = 1.3*np.ones(N)
for s in (-1, +1):
    dI, dph = eom(I0, ph, s)
    kur = om + (2*I0[0]*k0/N)*np.array([sum(sin(ph[j]-ph[i]) for j in range(N)) for i in range(N)])
    print('equal actions, s=%+d: dI=0? %s ; phi_dot = Kuramoto with k = +2 I k0 ? %s ; with k=-2 I k0 ? %s' % (
        s, np.allclose(dI, 0, atol=1e-8), np.allclose(dph, kur), np.allclose(dph, om-(kur-om))))
