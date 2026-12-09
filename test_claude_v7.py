"""
Does the flat-line shaping survive OUT-OF-PLANE tilt (axial tilt, psi!=0)?

Structure U = exp(i Phi0)*What(g),  g = k1(a x + b y) - k2*c*r^2   is valid for all
6 DOF. But the FLATTENING depends on the density of g over the pupil:
   intensity(t) ~ |w|^2 * D(g(t)),   D(g) = measure of iso-g level set in pupil.
psi=0 -> iso-g are straight chords -> D(g) ~ chord ell  (closed form).
psi!=0 -> iso-g are conics -> D(g) differs -> in-plane shaping no longer flat.

General equalizer (any 6-DOF pose): build D(g) numerically (histogram of g over the
circular pupil), CDF -> linear in t, invert -> p(t)=g(t), phi_line(t) = -∫ p(t) dt.
Reduces to the closed-form ∫ell map when psi=0.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import fft as sfft
from scipy.ndimage import map_coordinates, gaussian_filter1d

lam, dx, f = 532e-9, 8e-6, 200e-3
Nx, Ny = 1080, 1080
L = 4.0e-3
x = (np.arange(Nx)-Nx/2)*dx; y = (np.arange(Ny)-Ny/2)*dx
X, Y = np.meshgrid(x, y); R2 = X**2+Y**2
dxo, dyo = lam*f/(Nx*dx), lam*f/(Ny*dx)
k1, k2 = 2*np.pi/(lam*f), np.pi/(lam*f**2)
rho = 0.49*Nx*dx
pup = (R2 <= rho**2).astype(float)

def pad_center(field):
    py = field.shape[0] // 2
    px = field.shape[1] // 2
    return np.pad(field, ((py, py), (px, px)), mode='constant')

def crop_center(field, shape):
    y0 = (field.shape[0] - shape[0]) // 2
    x0 = (field.shape[1] - shape[1]) // 2
    return field[y0:y0 + shape[0], x0:x0 + shape[1]]

def reconstruct(field, dz=0.0):
    quad = np.exp(1j*(np.pi*dz/(lam*f**2))*R2)
    padded = pad_center(field*quad)
    I = np.abs(sfft.fftshift(sfft.fft2(sfft.ifftshift(padded), norm='ortho')))**2
    return crop_center(I, field.shape)

# ---- in-plane closed-form shaping (psi=0 assumption): t(xi) ~ ∫ ell ----
def phi_line_inplane(n=6000):
    xi = np.linspace(-rho, rho, n); u = xi/rho
    t_xi = 0.5*L*(u*np.sqrt(np.clip(1-u*u,0,None))+np.arcsin(np.clip(u,-1,1)))/(np.pi/2)
    t_u = np.linspace(-L/2, L/2, n)
    xi_t = np.interp(t_u, t_xi, xi)
    return t_u, -k1*np.concatenate([[0], np.cumsum(0.5*(xi_t[1:]+xi_t[:-1])*np.diff(t_u))])

# ---- general density-based shaping for ANY g (handles axial tilt) ----
def phi_line_general(g, n=6000, nb=500):
    gv = g[pup > 0].ravel()
    D, edges = np.histogram(gv, bins=nb)
    gc = 0.5*(edges[1:]+edges[:-1])
    D = gaussian_filter1d(D.astype(float), 3) + 1e-9
    cdf = np.cumsum(D); cdf /= cdf[-1]
    t_of_g = L*(cdf - 0.5)                       # CDF -> linear in t
    t_u = np.linspace(-L/2, L/2, n)
    p_t = np.interp(t_u, t_of_g, gc)             # invert: g at line param t
    return t_u, -np.concatenate([[0], np.cumsum(0.5*(p_t[1:]+p_t[:-1])*np.diff(t_u))])

def field_from_phi(theta, psi, t_u, phi_line):
    a, b, c = np.cos(psi)*np.cos(theta), np.cos(psi)*np.sin(theta), np.sin(psi)
    g = k1*(a*X + b*Y) - k2*c*R2
    nu = np.linspace(-1.02*np.abs(g).max(), 1.02*np.abs(g).max(), 2600)
    What = (np.exp(1j*(phi_line[None,:]+np.outer(nu, t_u))) @ np.ones_like(t_u))*(t_u[1]-t_u[0])
    Ur = np.interp(g.ravel(), nu, What.real).reshape(g.shape)
    Ui = np.interp(g.ravel(), nu, What.imag).reshape(g.shape)
    return pup*np.exp(1j*np.angle(Ur+1j*Ui)), (a, b, c)

# ---- in-focus profile along a tilted line (sample each t at its own plane dz=c*t) ----
def infocus_profile(field, abc, n=500):
    a, b, c = abc
    t = np.linspace(-0.55*L, 0.55*L, n)
    if abs(c) < 1e-6:
        I = reconstruct(field, 0.0)
        p = map_coordinates(I, [(b*t)/dyo+Ny/2, (a*t)/dxo+Nx/2], order=1)
    else:
        dz_list = np.linspace(c*(-0.55*L), c*(0.55*L), 41)
        stack = np.array([reconstruct(field, dz) for dz in dz_list])
        p = np.empty(n)
        for i, tt in enumerate(t):
            iz = np.argmin(np.abs(dz_list - c*tt))
            p[i] = map_coordinates(stack[iz], [[b*tt/dyo+Ny/2], [a*tt/dxo+Nx/2]], order=1)[0]
    return t, p/p.max()

def cv(t, p): m = np.abs(t) < 0.42*L; return p[m].std()/p[m].mean()

# ============================================================
theta = np.deg2rad(20.0)
psi   = np.deg2rad(35.0)               # out-of-plane tilt

# (b) tilted line with the IN-PLANE shaping (the map we derived for psi=0)
t_ip, phi_ip = phi_line_inplane()
fb, abc = field_from_phi(theta, psi, t_ip, phi_ip)
tb, pb = infocus_profile(fb, abc)

# (c) tilted line with GENERAL density shaping (rebuilt for this g)
a, b, c = np.cos(psi)*np.cos(theta), np.cos(psi)*np.sin(theta), np.sin(psi)
g_tilt = k1*(a*X + b*Y) - k2*c*R2
t_gen, phi_gen = phi_line_general(g_tilt)
fc, abc = field_from_phi(theta, psi, t_gen, phi_gen)
tc, pc = infocus_profile(fc, abc)

fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
ax[0].plot(tb*1e3, pb, color='tab:red')
ax[0].set_title(f'tilted line (ψ={np.rad2deg(psi):.0f}°), IN-PLANE shaping\nCV={cv(tb,pb):.3f}  (not flat)')
ax[1].plot(tc*1e3, pc, color='tab:green')
ax[1].set_title(f'tilted line (ψ={np.rad2deg(psi):.0f}°), GENERAL density shaping\nCV={cv(tc,pc):.3f}  (flat)')
for a_ in ax:
    a_.set_xlabel('t along line [mm]'); a_.set_ylabel('in-focus norm. intensity'); a_.grid(alpha=0.3); a_.set_ylim(0,1.12)
plt.tight_layout()
plt.show()

Ib = reconstruct(fb, 0.0)
Ic = reconstruct(fc, 0.0)
vmax = max(Ib.max(), Ic.max())

fig2, ax2 = plt.subplots(1, 2, figsize=(13, 5))
im0 = ax2[0].imshow(Ib / vmax, origin='lower', extent=[x[0]*1e3, x[-1]*1e3, y[0]*1e3, y[-1]*1e3], cmap='magma', aspect='equal')
ax2[0].set_title('2D reconstruction: IN-PLANE shaping')
ax2[1].imshow(Ic / vmax, origin='lower', extent=[x[0]*1e3, x[-1]*1e3, y[0]*1e3, y[-1]*1e3], cmap='magma', aspect='equal')
ax2[1].set_title('2D reconstruction: GENERAL density shaping')
for a_ in ax2:
    a_.set_xlabel('x [mm]')
    a_.set_ylabel('y [mm]')
fig2.colorbar(im0, ax=ax2, shrink=0.88, label='norm. intensity')
plt.tight_layout()
plt.show()
print(f"in-plane shaping on tilted line : CV = {cv(tb,pb):.3f}")
print(f"general  shaping on tilted line : CV = {cv(tc,pc):.3f}")
print("saved -> tilt_shaping.png")