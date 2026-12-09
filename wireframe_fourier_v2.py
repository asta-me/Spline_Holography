"""
Aperture-filling line CGH in the FOURIER regime — analytic quadratic chirp.

Extends wireframe_fourier_v1.py:
  v1:  U_slm = L * exp(i*Phi0) * sinc((L/2)*g)
       Amplitude concentrated on the iso-phase curve g = 0 (thin fringe).
       Phase-only encoding with real illumination wastes most of the light.

  v2:  Adds a quadratic phase  phi(t) = (chi/2)*t^2  along the segment.
       Stationary-phase: each SLM pixel (x,y) is mapped to  t* = -g/chi,
       spreading the amplitude over the band  |g| < chi*L/2.
       Setting chi = 2*gmax/L  fills the full pupil with ~uniform amplitude
       while keeping a uniform, in-focus line in the reconstruction.

Closed form via Fresnel integrals (chi > 0):
  U = exp(i*Phi0) * exp(-i*g^2/(2*chi)) * sqrt(pi/chi)
        * [ (C(u2) - C(u1)) + i*(S(u2) - S(u1)) ]
  u_{1,2} = sqrt(chi/pi) * (-/+L/2 + g/chi)

  chi -> 0  recovers  U = L * exp(i*Phi0) * sinc((L/2)*g)   [like in v1]

New in v2:
  - spread in [0,1]:  spread=0 -> v1, flat line phase, linear uniform on slm; spread=1 -> quadratic phase chirp along the line, full pupil fill
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import fft as sfft
from scipy.special import fresnel

# --- Physical Parameters ---
lam    = 532e-9
dx     = 8e-6
Nx, Ny = 1080, 1080
f      = 20e-3

# --- Target Line ---
x0, y0, z0 = 0.0, 0.0, 0.0
theta = np.deg2rad(0.0)
psi   = np.deg2rad(45.0)          # Testata in-plane ma dovrebbe funzionare correttament per i tilt
L     = 5e-3

a = np.cos(psi)*np.cos(theta); b = np.cos(psi)*np.sin(theta); c = np.sin(psi)

# --- Grids ---
x = (np.arange(Nx) - Nx/2)*dx
y = (np.arange(Ny) - Ny/2)*dx
X, Y = np.meshgrid(x, y)
R2 = X**2 + Y**2
dxo = lam*f/(Nx*dx); dyo = lam*f/(Ny*dx)
xo = (np.arange(Nx) - Nx/2)*dxo
yo = (np.arange(Ny) - Ny/2)*dyo
k1 = 2*np.pi/(lam*f); k2 = np.pi/(lam*f**2)

def usinc(s): return np.sinc(s/np.pi)   # unnormalized sinc: sin(s)/s

# --- Complex field on SLM ---
def spread_to_chi(spread):
    """Converte il parametro spread in chi (curvatura quadratica lungo la linea).
       spread = 0 -> chi = 0  (sinc puro, ampiezza concentrata su g=0)
       spread = 1 -> chi = 2*gmax/L  (ampiezza distribuita sull'SLM) """
    g    = k1*(a*X + b*Y) - k2*c*R2
    gmax = np.max(np.abs(g))
    return spread * 2*gmax / L   # [rad/m^2] curvatura: phi(t) = (chi/2)*t^2

def line_field(chi):
    """Campo complesso sull'SLM per una linea con curvatura di chirp chi.
       chi = 0  -> fase uniforme sulla linea, sinc stretto (come wireframe_fourier_v1.py)
       chi > 0  -> Fresnel integral form (ampiezza allargata sull'SLM)"""
    Phi0 = k1*(x0*X + y0*Y) - k2*z0*R2
    g    = k1*(a*X + b*Y) - k2*c*R2

    if chi == 0:
        return np.exp(1j*Phi0) * L * usinc(0.5*L*g)

    s = np.sqrt(chi/np.pi)
    S1, C1 = fresnel(s*(-L/2 + g/chi))
    S2, C2 = fresnel(s*( L/2 + g/chi))
    Fr = (C2 - C1) + 1j*(S2 - S1)
    return np.exp(1j*Phi0) * np.exp(-1j * g**2 / (2*chi)) * np.sqrt(np.pi/chi) * Fr

def reconstruct(field, dz=0.0):
    quad = np.exp(1j*(np.pi*dz/(lam*f**2))*R2)
    Ff = sfft.fftshift(sfft.fft2(sfft.ifftshift(field*quad), norm='ortho'))
    return np.abs(Ff)**2

# --- Run comparison ---
spread = 0.8                        # Parametro di spreading dell'ampiezza sull'SLM
chi  = spread_to_chi(spread)        # Curvatura quadratica lungo la linea (chi/2 t^2)
Udes = line_field(chi)              # Campo complesso sull'SLM
Ipo  = reconstruct(Udes,dz=0)       # Reconstruction at dz

# --- Figure ---
fig, ax = plt.subplots(1, 3, figsize=(14, 3))
lbl = 'no chirp (sinc)' if spread == 0 else f'spread={spread:.2f}'
im0 = ax[0].imshow(np.abs(Udes)/np.abs(Udes).max(), cmap='viridis', aspect='equal',
                   extent=[x[0]*1e3, x[-1]*1e3, y[-1]*1e3, y[0]*1e3])
ax[0].set_title(f'{lbl}\nSLM amplitude |U_desired|'); ax[0].set_ylabel('y [mm]')
im1 = ax[1].imshow(np.angle(Udes), cmap='twilight', aspect='equal',
                   extent=[x[0]*1e3, x[-1]*1e3, y[-1]*1e3, y[0]*1e3])
ax[1].set_title('SLM phase')
im2 = ax[2].imshow((Ipo/Ipo.max())**0.4, cmap='inferno', aspect='equal',
                   extent=[xo[0]*1e3, xo[-1]*1e3, yo[-1]*1e3, yo[0]*1e3])
ax[2].set_title('Reconstruction')
ax[2].set_xlabel("x' [mm]"); ax[2].set_ylabel("y' [mm]")
fig.colorbar(im0, ax=ax[0])
fig.colorbar(im1, ax=ax[1])
fig.colorbar(im2, ax=ax[2])
plt.tight_layout()
plt.show()



