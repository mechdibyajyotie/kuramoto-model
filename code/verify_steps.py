"""Recomputes every number quoted in the 'Step by step' boxes of Report_Part12.tex."""
import numpy as np
from scipy.special import i0, i1, iv
from scipy.optimize import brentq, fsolve
from scipy.integrate import quad

def show(name, val): print(f"{name:55s} {val}")

# ---- Part I --------------------------------------------------------------
T = quad(lambda p: 1/(1-0.6*np.sin(p)), 0, 2*np.pi)[0]
show("slip period dw=1,K=0.6 (quad / formula)", (T, 2*np.pi/0.8))
for K in (2.5, 6, 8):
    ph = np.arcsin(1.8/K); r = np.sqrt(K*K-1.8**2)
    show(f"locked K={K}: phi*, deg, K cos, tau", (ph, np.degrees(ph), r, 1/r))
for K in (1.1, 1.6):
    r = np.sqrt(1.8**2-K*K); show(f"drift K={K}: sqrt, period", (r, 2*np.pi/r))
ph = np.arcsin(0.2/1.5)
show("joggers: phi*, cos, Kcos, tau, omega*", (ph, np.cos(ph), 1.5*np.cos(ph), 1/(1.5*np.cos(ph)), (0.8+0.5)/1.5))
for dw in (-100, -60, -50):
    ph = -np.sqrt(dw*dw-1600); s = (dw-ph)/40
    show(f"drifting dw={dw}: sqrt, <sin>, th1, th2", (-ph, s, 100-20*s, 100-dw+20*s))
show("splitting K=.9,.99 exact / leading", [(np.sqrt(1-K*K), np.sqrt(2*(1-K))) for K in (.9, .99)])
cp, cm = (-1+np.sqrt(33))/8, (-1-np.sqrt(33))/8
a1 = np.sqrt(1-cp**2)*(1+2*cp); a2 = abs(np.sqrt(1-cm**2)*(1+2*cm))
show("c+, c-, sin+, sin-", (cp, cm, np.sqrt(1-cp**2), np.sqrt(1-cm**2)))
show("a1, a2, 3/a2, 3/a1, 3*3/a2 (Omega=3)", (a1, a2, 3/a2, 3/a1, 9/a2))

def F(p, K, O1, O2):
    a, b = p
    return [O1+K/3*(-2*np.sin(a)+np.sin(b)-np.sin(a+b)), O2+K/3*(-2*np.sin(b)+np.sin(a)-np.sin(a+b))]
def J(p, K):
    a, b = p; s = a+b
    return K/3*np.array([[-2*np.cos(a)-np.cos(s), np.cos(b)-np.cos(s)], [np.cos(a)-np.cos(s), -2*np.cos(b)-np.cos(s)]])
p = fsolve(F, [-.17, -.10], args=(3, -.5, -.3), xtol=1e-14)
show("locked run: fixed point", p)
show("   sines", (np.sin(p[0]), np.sin(p[1]), np.sin(p.sum())))
show("   eigenvalues", np.linalg.eigvals(J(p, 3)))
show("   theta-dots", (1+np.sin(p[0])+np.sin(p.sum()), .5+np.sin(p[1])-np.sin(p[0]), .2-np.sin(p[1])-np.sin(p.sum())))
K = 5.5; a = np.arcsin(1/K)
show("B1 eig Ps", np.linalg.eigvals(J((a, -a), K))); show("B1 eig Pu", np.linalg.eigvals(J((np.pi-a, a-np.pi), K)))
for d in (np.arcsin(4/K), np.pi-np.arcsin(4/K)):
    for sg in (1, -1):
        u = sg*np.arccos(-.5*np.cos(d/2)); ph = (u-d/2, u+d/2)
        show(f"B2 delta={d:.5f} u={u:+.4f}", (np.round(ph, 4), np.abs(F(ph, K, 1, -1)).max(), np.round(np.linalg.eigvals(J(ph, K)), 3)))

# ---- Part II -------------------------------------------------------------
ph = np.arcsin(1/3)
show("2 osc k=3: r*, r_u, V''(r*), V''(r_u)", (np.cos(ph/2), np.sin(ph/2), 3*(2*np.cos(ph/2)**2-1), 3*(2*np.sin(ph/2)**2-1)))
g0 = 1/np.sqrt(2*np.pi); kc = 2/(np.pi*g0)
show("Gaussian: g(0), kc, kc^4, coefficient 16/(pi kc^4 |g''|)", (g0, kc, kc**4, 16/(np.pi*kc**4*g0)))
gam, a = .5, 1.3
show("Lorentz integral (quad / closed form)", (quad(lambda x: np.cos(x)**2/(gam**2+a*a*np.sin(x)**2), -np.pi/2, np.pi/2)[0], np.pi/(a*a*gam)*(np.sqrt(gam**2+a*a)-gam)))
show("int cos^2 sin^2 (quad / pi/8)", (quad(lambda x: np.cos(x)**2*np.sin(x)**2, -np.pi/2, np.pi/2)[0], np.pi/8))
show("I1(4), I0(4), ratio", (i1(4), i0(4), i1(4)/i0(4)))
show("von Mises <cos^2> - <cos>^2 and standard error (4e6)", (lambda v: (v, np.sqrt(v)/2000))((1+iv(2, 4)/i0(4))/2-(i1(4)/i0(4))**2))
show("Euler weak slope ln(7.4e-2/6.7e-3)/ln 8", np.log(7.4e-2/6.7e-3)/np.log(8))
r0 = 0.8315
show("t_1/2 prediction N=100, 1e4 (k=2)", [2*(0.5*np.log(N)+np.log(r0/2)) for N in (100, 1e4)])
for T in (1, 1.4):
    D = T*T/2; f = lambda r: r-i1(2*r/D)/i0(2*r/D)
    show(f"polar T={T}: D, kc, lambda, r*", (D, T*T, 1-D, brentq(f, 1e-6, .9999)))
D = .98; show("T=1.4: small-amplitude r, fuller r", (np.sqrt(.04/D), np.sqrt(8*D*D*.04/8)))
show("T=1.6: (1-k/kc)^-1/2, times N^-1/2 (N=1000)", ((1-2/2.56)**-.5, (1-2/2.56)**-.5*1000**-.5))
