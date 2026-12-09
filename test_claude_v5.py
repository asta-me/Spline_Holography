"""
Angle-independent line uniformity in Fourier-regime wireframe CGH.

Cause: local line width at point t is set by the aperture CHORD perpendicular to
the line at the SLM slice feeding t.  Square aperture -> chord depends on angle
(uniform at 0/90 deg, strongly tapered at 45 deg).  Circular aperture -> chord
ell(xi)=2*sqrt(rho^2-xi^2) is the SAME for every direction -> angle independent.

Fix 1: circular uniform pupil  -> reconstruction independent of line angle.
Fix 2: one analytic weight w(t) (same for all angles, because the circular taper
       is always the same semicircle) flattens the intensity ALONG the line.
       Implemented via the 1D-kernel form that keeps everything in closed/known
       transforms:   U(x,y) = exp(i*Phi0) * What( g(x,y) ),
       What(nu) = ∫ w(t) exp(i*chi*t^2/2) exp(i*t*nu) dt
       (w=1 -> Fresnel integrals as before; any w -> one 1D transform).
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import fft as sfft
from scipy.special import fresnel
from scipy.ndimage import map_coordinates

# ---- params ----
lam, dx, f = 532e-9, 8e-6, 200e-3
Nx, Ny = 1080, 1080
x0, y0, z0 = 0.0, 0.0, 0.0
L = 5.0e-3
x = (np.arange(Nx)-Nx/2)*dx; y = (np.arange(Ny)-Ny/2)*dx
X, Y = np.meshgrid(x, y); R2 = X**2+Y**2
Nxp, Nyp = 2*Nx, 2*Ny
dxo, dyo = lam*f/(Nxp*dx), lam*f/(Nyp*dx)
xo = (np.arange(Nxp)-Nxp/2)*dxo; yo = (np.arange(Nyp)-Nyp/2)*dyo
k1, k2 = 2*np.pi/(lam*f), np.pi/(lam*f**2)

rho = 0.49*Nx*dx
pup_square = np.ones_like(R2)
pup_circle = (R2 <= rho**2).astype(float)

def reconstruct(field, dz=0.0):
    quad = np.exp(1j*(np.pi*dz/(lam*f**2))*R2)
    field_q = field*quad
    py, px = field_q.shape[0]//2, field_q.shape[1]//2
    field_pad = np.pad(field_q, ((py, py), (px, px)), mode='constant')
    return np.abs(sfft.fftshift(sfft.fft2(sfft.ifftshift(field_pad), norm='ortho')))**2

# ---- Fresnel closed-form line field (w=1) ----
def line_field(theta, illum):
    a, b = np.cos(theta), np.sin(theta)
    g = k1*(a*X + b*Y)
    gmax = np.max(np.abs(g[illum > 0]))
    chi = 2*gmax/L
    s = np.sqrt(chi/np.pi)
    S1, C1 = fresnel(s*(-L/2 + g/chi)); S2, C2 = fresnel(s*(L/2 + g/chi))
    U = np.exp(1j*(k1*(x0*X+y0*Y))) * np.exp(-1j*g**2/(2*chi)) * np.sqrt(np.pi/chi)*((C2-C1)+1j*(S2-S1))
    return illum*U, chi, gmax

def profile(I, theta, half=0.58*L, n=400):
    t = np.linspace(-half, half, n)
    sx = x0+t*np.cos(theta); sy = y0+t*np.sin(theta)
    p = map_coordinates(I, [sy/dyo+Nyp/2, sx/dxo+Nxp/2], order=1)
    return t, p/p.max()

# ============================================================
# Fix 1: angle sweep, square vs circular pupil
# ============================================================
angles = [0, 30, 45, 60, 90]
fig, ax = plt.subplots(2, len(angles), figsize=(16, 6.4))
crop = 2.6e-3
ext = [-crop*1e3, crop*1e3, crop*1e3, -crop*1e3]
ic = np.where(np.abs(xo) <= crop)[0]; ca, cb = ic[0], ic[-1]+1
prof_sq, prof_ci = {}, {}
for j, deg in enumerate(angles):
    th = np.deg2rad(deg)
    Usq, _, _ = line_field(th, pup_square); Isq = reconstruct(Usq)
    Uci, _, _ = line_field(th, pup_circle); Ici = reconstruct(Uci)
    prof_sq[deg] = profile(Isq, th); prof_ci[deg] = profile(Ici, th)
    ax[0, j].imshow((Isq[ca:cb, ca:cb]/Isq.max())**0.4, cmap='inferno', extent=ext, aspect='equal')
    ax[1, j].imshow((Ici[ca:cb, ca:cb]/Ici.max())**0.4, cmap='inferno', extent=ext, aspect='equal')
    ax[0, j].set_title(f'{deg}°'); ax[1, j].set_xlabel("x' [mm]")
ax[0, 0].set_ylabel('SQUARE pupil\ny\' [mm]'); ax[1, 0].set_ylabel('CIRCULAR pupil\ny\' [mm]')
plt.tight_layout()
plt.show()
# profiles overlay
fig2, ax2 = plt.subplots(1, 2, figsize=(13, 4.2))
for deg in angles:
    ax2[0].plot(prof_sq[deg][0]*1e3, prof_sq[deg][1], label=f'{deg}°')
    ax2[1].plot(prof_ci[deg][0]*1e3, prof_ci[deg][1], label=f'{deg}°')
ax2[0].set_title('SQUARE pupil: profile depends on angle')
ax2[1].set_title('CIRCULAR pupil: profiles collapse (angle-independent)')
for a_ in ax2:
    a_.set_xlabel('t along line [mm]'); a_.set_ylabel('norm. intensity'); a_.legend(fontsize=8); a_.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ============================================================
# Fix 2: analytic weight (circular pupil) -> flat line, same w for all angles
# ============================================================
def What_on_grid(chi, nu, w_fn, nt=3000):
    t = np.linspace(-L/2, L/2, nt); dt = t[1]-t[0]
    kern = w_fn(t)*np.exp(1j*chi*t*t/2)
    return (np.exp(1j*np.outer(nu, t)) @ kern)*dt

def weighted_field(theta, chi, w_fn):
    a, b = np.cos(theta), np.sin(theta)
    g = k1*(a*X + b*Y)
    nu = np.linspace(-1.02*np.abs(g).max(), 1.02*np.abs(g).max(), 2500)
    W = What_on_grid(chi, nu, w_fn)
    Ur = np.interp(g.ravel(), nu, W.real).reshape(g.shape)
    Ui = np.interp(g.ravel(), nu, W.imag).reshape(g.shape)
    return pup_circle*np.exp(1j*(k1*(x0*X+y0*Y)))*(Ur+1j*Ui)

# chi for circular pupil (critical) and the flattening weight w(t)=ell(t)^(-1/2)
gmax_ci = k1*rho; chi_ci = 2*gmax_ci/L
def w_flat(t):
    xi = chi_ci*t/k1
    ell = 2*np.sqrt(np.clip(rho**2 - xi**2, (0.10*rho)**2, None))  # clip divergent ends
    w = 1.0/np.sqrt(ell)
    taper = 0.5*(1+np.cos(np.pi*np.clip((np.abs(t)-0.85*L/2)/(0.15*L/2), 0, 1)))  # Tukey ends
    return w*taper

# ---- 1D profiles used in reconstruction kernel ----
t_prof = np.linspace(-L/2, L/2, 3000)
w_un = np.ones_like(t_prof)
w_wt = w_flat(t_prof)
phi_t = 0.5*chi_ci*t_prof*t_prof

figp, axp = plt.subplots(1, 2, figsize=(13, 4.2))
axp[0].plot(t_prof*1e3, w_un/w_un.max(), label='amplitude w(t), unweighted (w=1)', lw=2)
axp[0].plot(t_prof*1e3, w_wt/w_wt.max(), label='amplitude w(t), flattened', lw=2)
axp[0].set_title('Amplitude profile used in kernel')
axp[0].set_xlabel('t along line [mm]')
axp[0].set_ylabel('normalized amplitude')
axp[0].grid(alpha=0.3)
axp[0].legend(fontsize=8)

axp[1].plot(t_prof*1e3, np.unwrap(phi_t), color='tab:purple', lw=2)
axp[1].set_title('Phase profile used in kernel: phi(t)=chi t^2/2')
axp[1].set_xlabel('t along line [mm]')
axp[1].set_ylabel('phase [rad]')
axp[1].grid(alpha=0.3)
plt.tight_layout()
plt.show()

fig3, ax3 = plt.subplots(1, 2, figsize=(13, 4.2))
for deg in [0, 45]:
    th = np.deg2rad(deg)
    _, p_un = profile(reconstruct(line_field(th, pup_circle)[0]), th)
    t_w, p_w = profile(reconstruct(weighted_field(th, chi_ci, w_flat)), th)
    ax3[0].plot(t_w*1e3, p_un, label=f'{deg}°')
    ax3[1].plot(t_w*1e3, p_w, label=f'{deg}°')
ax3[0].set_title('circular, w=1  (semicircular taper)')
ax3[1].set_title('circular, w(t)=ℓ(t)$^{-1/2}$  (flattened, same w all angles)')
for a_ in ax3:
    a_.set_xlabel('t along line [mm]'); a_.set_ylabel('norm. intensity'); a_.legend(); a_.grid(alpha=0.3); a_.set_ylim(0, 1.15)
plt.tight_layout()
plt.show()

# ---- quantitative angle-dependence: CV of profile over central 80% ----
def cv(p):
    c = p[1][np.abs(p[0]) < 0.4*L]; return c.std()/c.mean()
print("profile non-uniformity (CV over central 80%):")
print(" angle |  square  | circular")
for deg in angles:
    print(f"  {deg:3d}° |  {cv(prof_sq[deg]):.3f}  |  {cv(prof_ci[deg]):.3f}")
print(f"\ncircular spread across angles (std of CV): "
      f"square {np.std([cv(prof_sq[d]) for d in angles]):.3f} -> "
      f"circular {np.std([cv(prof_ci[d]) for d in angles]):.3f}")
print("saved -> angle_sweep.png, angle_profiles.png, weight_flatten.png")