"""
Aperture-filling line CGH in the FOURIER regime via an ANALYTIC quadratic chirp.

Problem: U_slm for a focused segment has amplitude concentrated on the curve g=0.
         -> phase-only with uniform/Gaussian illumination wastes most of the light.

Fix: add a smooth quadratic phase phi(t) = (chi/2) t^2 ALONG the segment.
     Stationary phase maps SLM point (x,y) -> line point t* = -g/chi, so the
     amplitude spreads over the region |g| < chi*L/2.  chi = 2*gmax/L fills the
     whole pupil with ~uniform amplitude (and keeps a uniform in-focus line).

Closed form (complete the square in t -> Fresnel integrals C,S):
   U = exp(i*Phi0) * exp(-i g^2/(2 chi)) * sqrt(pi/chi) *
       [ (C(u2)-C(u1)) + i(S(u2)-S(u1)) ],   u_{1,2}=sqrt(chi/pi)*(-+L/2 + g/chi)
   chi -> 0 recovers L*sinc(L g/2).
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import fft as sfft
from scipy.special import fresnel

# ----------------------------- physical parameters -----------------------------
lam    = 532e-9
dx     = 8e-6
Nx, Ny = 1080, 1080
f      = 200e-3

# ----------------------------- target line (6 DOF) -----------------------------
x0, y0, z0 = 0.0, 0.0, 0.0
theta = np.deg2rad(0.0)
psi   = np.deg2rad(0.0)          # in-plane for a clean comparison (spread works for any pose)
L     = 2e-3

ILLUM = 'gaussian'               # 'gaussian' | 'uniform'  (real pupil)

a = np.cos(psi)*np.cos(theta); b = np.cos(psi)*np.sin(theta); c = np.sin(psi)

# ----------------------------- grids -----------------------------
x = (np.arange(Nx) - Nx/2)*dx
y = (np.arange(Ny) - Ny/2)*dx
X, Y = np.meshgrid(x, y)
R2 = X**2 + Y**2
dxo = lam*f/(Nx*dx); dyo = lam*f/(Ny*dx)
xo = (np.arange(Nx) - Nx/2)*dxo
yo = (np.arange(Ny) - Ny/2)*dyo
k1 = 2*np.pi/(lam*f); k2 = np.pi/(lam*f**2)

# illumination (the field amplitude we are actually stuck with on the SLM)
if ILLUM == 'gaussian':
    w0 = 0.40*(Nx*dx)            # waist ~ aperture
    A_illum = np.exp(-R2/w0**2)
else:
    A_illum = (np.abs(X) <= Nx*dx/2) & (np.abs(Y) <= Ny*dx/2)
    A_illum = A_illum.astype(float)

def usinc(s): return np.sinc(s/np.pi)

# ----------------------------- desired complex field -----------------------------
def desired_field(spread):
    """spread=0 -> plain sinc (concentrated). spread=1 -> chirp filling the pupil."""
    Phi0 = k1*(x0*X + y0*Y) - k2*z0*R2
    g    = k1*(a*X + b*Y) - k2*c*R2
    gmax = np.max(np.abs(g))
    chi  = spread*2*gmax/L
    s = np.sqrt(chi/np.pi)
    S1, C1 = fresnel(s*(-L/2 + g/chi))
    S2, C2 = fresnel(s*( L/2 + g/chi))
    Fr = (C2 - C1) + 1j*(S2 - S1)
    return np.exp(1j*Phi0)*np.exp(-1j*g**2/(2*chi))*np.sqrt(np.pi/chi)*Fr

def slm_field(Udes, phase_only):
    """Physical field leaving the SLM under the real illumination."""
    if phase_only:
        return A_illum*np.exp(1j*np.angle(Udes))   # only phase is controllable
    return Udes                                     # ideal complex (reference)

def reconstruct(field, dz=0.0):
    quad = np.exp(1j*(np.pi*dz/(lam*f**2))*R2)
    Ff = sfft.fftshift(sfft.fft2(sfft.ifftshift(field*quad), norm='ortho'))
    return np.abs(Ff)**2

# ----------------------------- line ROI & efficiency -----------------------------
def line_metrics(I):
    """efficiency in-band, stray fraction out-of-band, and intensity CV along line."""
    px = xo[None,:] - x0; py = yo[:,None] - y0
    along = px*np.cos(theta) + py*np.sin(theta)
    perp  = -px*np.sin(theta) + py*np.cos(theta)
    band  = (np.abs(perp) < 4*dxo) & (np.abs(along) < 0.6*L)
    eff   = I[band].sum()/I.sum()
    from scipy.ndimage import map_coordinates
    s = np.linspace(-0.4*L, 0.4*L, 200)
    sx = x0 + s*np.cos(theta); sy = y0 + s*np.sin(theta)
    prof = map_coordinates(I, [sy/dyo + Ny/2, sx/dxo + Nx/2], order=1)
    cv = prof.std()/prof.mean()
    return eff, 1-eff, cv

# ----------------------------- run comparison -----------------------------
results = {}
for spread in (0.0, 1.0):
    Udes = desired_field(spread)
    Ipo  = reconstruct(slm_field(Udes, phase_only=False))
    eff, stray, cv = line_metrics(Ipo)
    results[spread] = (Udes, Ipo, eff)
    tag = 'NO chirp ' if spread == 0 else 'chirp    '
    fill = 100*np.mean(np.abs(Udes) > 0.1*np.abs(Udes).max())
    print(f"{tag}| pupil fill {fill:5.1f}% | in-line eff {100*eff:5.1f}% | "
          f"stray {100*stray:5.1f}% | line non-uniformity CV {cv:5.2f}")

# ----------------------------- figure -----------------------------
fig, ax = plt.subplots(2, 3, figsize=(14, 8))
w = 1.6*L*1e3
for row, spread in enumerate((0.0, 1.0)):
    Udes, Ipo, eff = results[spread]
    lbl = 'no chirp (sinc)' if spread == 0 else 'quadratic chirp'
    ax[row,0].imshow(np.abs(Udes)/np.abs(Udes).max(), cmap='viridis', aspect='auto',
                     extent=[x[0]*1e3, x[-1]*1e3, y[-1]*1e3, y[0]*1e3])
    ax[row,0].set_title(f'{lbl}\nSLM amplitude |U_desired|'); ax[row,0].set_ylabel('y [mm]')
    ax[row,1].imshow(np.angle(Udes), cmap='twilight', aspect='auto',
                     extent=[x[0]*1e3, x[-1]*1e3, y[-1]*1e3, y[0]*1e3])
    ax[row,1].set_title('SLM phase (what we display)')
    ax[row,2].imshow((Ipo/Ipo.max())**0.4, cmap='inferno', aspect='auto',
                     extent=[xo[0]*1e3, xo[-1]*1e3, yo[-1]*1e3, yo[0]*1e3])
    ax[row,2].set_xlim(x0*1e3-w, x0*1e3+w); ax[row,2].set_ylim(y0*1e3-w, y0*1e3+w)
    ax[row,2].set_title(f'PHASE-ONLY reconstruction\nline efficiency = {100*eff:.1f}%')
for a_ in ax[1,:]: a_.set_xlabel('x [mm]' if True else '')
ax[1,2].set_xlabel("x' [mm]")
plt.tight_layout()
plt.show()
# plt.savefig('/home/claude/fourier_line_spread.png', dpi=130, bbox_inches='tight')
# print("saved -> fourier_line_spread.png")