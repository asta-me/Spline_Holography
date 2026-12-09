"""
Angle sweep in FOURIER regime: rectangular vs circular pupil.

Osservazione (pratica):
	- Con illuminazione rettangolare (apertura piena SLM), le linee orizzontali ottenute
		con questo metodo risultano molto buone. Tuttavia, ruotando la linea, il profilo
		lungo la linea cambia: la uniformita non e invariata con l'angolo.
	- Con illuminazione circolare, le linee appaiono in genere un po piu "brutte" perche
		emerge il tipico profilo semicircolare, ma tale profilo resta sostanzialmente uguale
		per tutti gli angoli: si ottiene quindi indipendenza dall'angolo.
	- Prossimo passo: mantenere l'indipendenza angolare della pupilla circolare e
		compensare/flattenare il profilo semicircolare.

Model (in-plane, psi=0):
	U(x,y) = exp(i*Phi0) * exp(-i*g^2/(2*chi)) * sqrt(pi/chi)
					 * [ (C(u2)-C(u1)) + i*(S(u2)-S(u1)) ]

	g = k1*(a*X + b*Y),    a=cos(theta), b=sin(theta)
	u1, u2 as in the Fresnel closed form.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import fft as sfft
from scipy.special import fresnel
from scipy.ndimage import map_coordinates

# --- Physical Parameters ---
lam    = 532e-9
dx     = 8e-6
Nx, Ny = 1080, 1080
f      = 200e-3

# --- Target Line ---
x0, y0, z0 = 0.0, 0.0, 0.0
psi = np.deg2rad(0.0)
L   = 4e-3
angles_deg = [0, 30, 45, 60, 90]

# --- Grids ---
x = (np.arange(Nx) - Nx/2) * dx
y = (np.arange(Ny) - Ny/2) * dx
X, Y = np.meshgrid(x, y)
R2 = X**2 + Y**2

# Padded reconstruction grid
Nxp, Nyp = 2 * Nx, 2 * Ny
dxo = lam * f / (Nxp * dx)
dyo = lam * f / (Nyp * dx)
xo = (np.arange(Nxp) - Nxp/2) * dxo
yo = (np.arange(Nyp) - Nyp/2) * dyo

k1 = 2 * np.pi / (lam * f)
k2 = np.pi / (lam * f**2)

# --- Pupils ---
rho = 0.49 * Nx * dx
pup_rect = np.ones_like(R2)                  # rettangolare (apertura piena SLM)
pup_circ = (R2 <= rho**2).astype(float)      # circolare


def reconstruct(field, dz=0.0):
	"""Fraunhofer/Fresnel-at-focus reconstruction with zero-padding before FFT."""
	quad = np.exp(1j * (np.pi * dz / (lam * f**2)) * R2)
	field_q = field * quad
	py, px = field_q.shape[0] // 2, field_q.shape[1] // 2
	field_pad = np.pad(field_q, ((py, py), (px, px)), mode='constant')
	Ff = sfft.fftshift(sfft.fft2(sfft.ifftshift(field_pad), norm='ortho'))
	return np.abs(Ff)**2


def line_field(theta, illum):
	"""Closed-form Fresnel line field (quadratic chirp critical for selected pupil)."""
	a = np.cos(psi) * np.cos(theta)
	b = np.cos(psi) * np.sin(theta)
	c = np.sin(psi)

	Phi0 = k1 * (x0 * X + y0 * Y) - k2 * z0 * R2
	g = k1 * (a * X + b * Y) - k2 * c * R2

	gmax = np.max(np.abs(g[illum > 0]))
	chi = 2 * gmax / L
	s = np.sqrt(chi / np.pi)

	S1, C1 = fresnel(s * (-L/2 + g/chi))
	S2, C2 = fresnel(s * (L/2 + g/chi))
	Fr = (C2 - C1) + 1j * (S2 - S1)

	U = np.exp(1j * Phi0) * np.exp(-1j * g**2 / (2 * chi)) * np.sqrt(np.pi / chi) * Fr
	return illum * U


def line_profile(I, theta, half=0.58 * L, n=450):
	"""Sample intensity along the reconstructed line direction."""
	t = np.linspace(-half, half, n)
	sx = x0 + t * np.cos(theta)
	sy = y0 + t * np.sin(theta)
	p = map_coordinates(I, [sy / dyo + Nyp / 2, sx / dxo + Nxp / 2], order=1)
	return t, p / p.max()


# --- Run sweep ---
crop = 2.6e-3
ext = [-crop * 1e3, crop * 1e3, crop * 1e3, -crop * 1e3]
ic = np.where(np.abs(xo) <= crop)[0]
ca, cb = ic[0], ic[-1] + 1

prof_rect = {}
prof_circ = {}

fig, ax = plt.subplots(2, len(angles_deg), figsize=(16, 6.4))
for j, deg in enumerate(angles_deg):
	th = np.deg2rad(deg)

	U_rect = line_field(th, pup_rect)
	U_circ = line_field(th, pup_circ)
	I_rect = reconstruct(U_rect)
	I_circ = reconstruct(U_circ)

	prof_rect[deg] = line_profile(I_rect, th)
	prof_circ[deg] = line_profile(I_circ, th)

	ax[0, j].imshow((I_rect[ca:cb, ca:cb] / I_rect.max())**0.4,
					cmap='inferno', extent=ext, aspect='equal')
	ax[1, j].imshow((I_circ[ca:cb, ca:cb] / I_circ.max())**0.4,
					cmap='inferno', extent=ext, aspect='equal')
	ax[0, j].set_title(f'{deg} deg')
	ax[1, j].set_xlabel("x' [mm]")

ax[0, 0].set_ylabel("RETANGULAR pupil\ny' [mm]")
ax[1, 0].set_ylabel("CIRCULAR pupil\ny' [mm]")
plt.tight_layout()
plt.show()


# --- Profile overlays ---
fig2, ax2 = plt.subplots(1, 2, figsize=(13, 4.2))
for deg in angles_deg:
	t_r, p_r = prof_rect[deg]
	t_c, p_c = prof_circ[deg]
	ax2[0].plot(t_r * 1e3, p_r, label=f'{deg} deg')
	ax2[1].plot(t_c * 1e3, p_c, label=f'{deg} deg')

ax2[0].set_title('RECTANGULAR pupil: profile changes with angle')
ax2[1].set_title('CIRCULAR pupil: profiles nearly collapse')
for a_ in ax2:
	a_.set_xlabel('t along line [mm]')
	a_.set_ylabel('norm. intensity')
	a_.legend(fontsize=8)
	a_.grid(alpha=0.3)

plt.tight_layout()
plt.show()
