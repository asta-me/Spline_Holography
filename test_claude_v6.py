"""
Flat, angle-independent line from a UNIFORM CIRCULAR pupil, PHASE-ONLY.

With a circular pupil the quadratic chirp gives a semicircular line profile
(= projection of the disk through a cylindrical lens). Phase-only can't fix this
with amplitude. Instead we redistribute with a SHAPED phase: choose the ray map
t(xi) so that the chord-weighted input energy maps to a UNIFORM output line.

Energy conservation (uniform disk):  ell(xi) dxi  ~  const dt
  => t(xi) = (L/2) * [ xi*sqrt(rho^2-xi^2)/rho^2 + asin(xi/rho) ] / (pi/2)   (closed form)
Local frequency of the SLM phase along the line direction:  dphi/dt = -k1 * xi(t)
  => phi_line(t) = -k1 * integral xi(t) dt           (1D, known integral)
Synthesis kernel:  What(nu) = integral exp(i phi_line(t)) exp(i t nu) dt
  U(x,y) = exp(i Phi0) * What(g(x,y)).
Quadratic chirp is the special case phi_line = chi t^2/2 (=> semicircle).
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import fft as sfft
from scipy.special import fresnel
from scipy.ndimage import map_coordinates

lam, dx, f = 532e-9, 8e-6, 200e-3
Nx, Ny = 1080, 1080
L = 4.0e-3
x = (np.arange(Nx)-Nx/2)*dx; y = (np.arange(Ny)-Ny/2)*dx
X, Y = np.meshgrid(x, y); R2 = X**2+Y**2
dxo, dyo = lam*f/(Nx*dx), lam*f/(Ny*dx)
xo = (np.arange(Nx)-Nx/2)*dxo; yo = (np.arange(Ny)-Ny/2)*dyo
k1 = 2*np.pi/(lam*f)
rho = 0.49*Nx*dx
pup = (R2 <= rho**2).astype(float)

def reconstruct(field):
    return np.abs(sfft.fftshift(sfft.fft2(sfft.ifftshift(field), norm='ortho')))**2

def profile(I, theta, half=0.58*L, n=600):
    t = np.linspace(-half, half, n)
    p = map_coordinates(I, [(t*np.sin(theta))/dyo+Ny/2, (t*np.cos(theta))/dxo+Nx/2], order=1)
    return t, p/p.max()

# ---------- quadratic chirp (reference, gives semicircle) ----------
def field_quadratic(theta):
    a, b = np.cos(theta), np.sin(theta)
    g = k1*(a*X + b*Y)
    gmax = k1*rho; chi = 2*gmax/L
    s = np.sqrt(chi/np.pi)
    S1, C1 = fresnel(s*(-L/2+g/chi)); S2, C2 = fresnel(s*(L/2+g/chi))
    U = np.exp(-1j*g**2/(2*chi))*np.sqrt(np.pi/chi)*((C2-C1)+1j*(S2-S1))
    return pup*np.exp(1j*np.angle(U))          # phase-only

# ---------- shaped phase (flat line) ----------
def make_phi_line(n=6000):
    xi = np.linspace(-rho, rho, n); u = xi/rho
    t_xi = 0.5*L*(u*np.sqrt(np.clip(1-u*u, 0, None)) + np.arcsin(np.clip(u, -1, 1)))/(np.pi/2)
    t_u = np.linspace(-L/2, L/2, n)
    xi_t = np.interp(t_u, t_xi, xi)                       # invert mapping
    phi = -k1*np.concatenate([[0], np.cumsum(0.5*(xi_t[1:]+xi_t[:-1])*np.diff(t_u))])
    return t_u, phi

t_u, phi_line = make_phi_line()

def field_shaped(theta):
    a, b = np.cos(theta), np.sin(theta)
    g = k1*(a*X + b*Y)
    nu = np.linspace(-1.02*np.abs(g).max(), 1.02*np.abs(g).max(), 2600)
    What = (np.exp(1j*(phi_line[None, :] + np.outer(nu, t_u))) @ np.ones_like(t_u))*(t_u[1]-t_u[0])
    Ur = np.interp(g.ravel(), nu, What.real).reshape(g.shape)
    Ui = np.interp(g.ravel(), nu, What.imag).reshape(g.shape)
    U = Ur + 1j*Ui
    return pup*np.exp(1j*np.angle(U))          # phase-only

# ---------- compare ----------
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
cvq, cvs = [], []
for deg in [0, 30, 45, 60]:
    th = np.deg2rad(deg)
    tq, pq = profile(reconstruct(field_quadratic(th)), th)
    ts, ps = profile(reconstruct(field_shaped(th)), th)
    ax[0].plot(tq*1e3, pq, label=f'{deg}°')
    ax[1].plot(ts*1e3, ps, label=f'{deg}°')
    cvq.append(pq[np.abs(tq) < 0.42*L].std()/pq[np.abs(tq) < 0.42*L].mean())
    cvs.append(ps[np.abs(ts) < 0.42*L].std()/ps[np.abs(ts) < 0.42*L].mean())
ax[0].set_title('quadratic chirp (circular pupil): semicircle')
ax[1].set_title('shaped phase (circular pupil): flat')
for a_ in ax:
    a_.set_xlabel('t along line [mm]'); a_.set_ylabel('norm. intensity'); a_.legend(); a_.grid(alpha=0.3); a_.set_ylim(0, 1.12)
plt.tight_layout()
plt.show()
print(f"central-80% CV  quadratic: {np.mean(cvq):.3f}   shaped: {np.mean(cvs):.3f}")
print(f"angle spread (std of CV)  quadratic: {np.std(cvq):.3f}   shaped: {np.std(cvs):.3f}")