"""
Export an x-y-z TIFF stack (one xy reconstruction per propagation plane dz) of the
chirp-spread line, calibrated in microns for ImageJ.  Out-of-plane tilt (psi!=0) so
that, scrolling along z, the in-focus point should travel along the segment.
"""

import numpy as np
from scipy import fft as sfft
from scipy.special import fresnel
import tifffile
import matplotlib.pyplot as plt

# ---- params ----
lam, dx, f = 532e-9, 8e-6, 200e-3
Nx, Ny = 1080, 1080
x0, y0, z0 = 1.0e-3, 0.0, 0.0
theta = np.deg2rad(20.0)          # in-plane azimuth
psi   = np.deg2rad(45.0)          # out-of-plane tilt -> focus travels along z
L     = 8.0e-3
spread = 1.0

a = np.cos(psi)*np.cos(theta); b = np.cos(psi)*np.sin(theta); c = np.sin(psi)
x = (np.arange(Nx)-Nx/2)*dx; y = (np.arange(Ny)-Ny/2)*dx
X, Y = np.meshgrid(x, y); R2 = X**2+Y**2
dxo, dyo = lam*f/(Nx*dx), lam*f/(Ny*dx)
xo = (np.arange(Nx)-Nx/2)*dxo; yo = (np.arange(Ny)-Ny/2)*dyo
k1, k2 = 2*np.pi/(lam*f), np.pi/(lam*f**2)
A_illum = np.exp(-R2/(0.40*Nx*dx)**2)
A_illum = 1


# ---- chirp field (Fresnel closed form), phase-only ----
Phi0 = k1*(x0*X+y0*Y) - k2*z0*R2
g = k1*(a*X+b*Y) - k2*c*R2
gmax = np.max(np.abs(g)); chi = spread*2*gmax/L
s = np.sqrt(chi/np.pi)
S1,C1 = fresnel(s*(-L/2+g/chi)); S2,C2 = fresnel(s*(L/2+g/chi))
Udes = np.exp(1j*Phi0)*np.exp(-1j*g**2/(2*chi))*np.sqrt(np.pi/chi)*((C2-C1)+1j*(S2-S1))
field = A_illum*np.exp(1j*np.angle(Udes))

def reconstruct(dz):
    quad = np.exp(1j*(np.pi*dz/(lam*f**2))*R2)
    return np.abs(sfft.fftshift(sfft.fft2(sfft.ifftshift(field*quad), norm='ortho')))**2

# ---- z range: cover the axial extent of the tilted segment + margin ----
dz_half = 0.5*L*np.sin(psi) + 1.0e-3           # half axial span + 1 mm margin
Nz = 61
dz_list = np.linspace(-dz_half, dz_half, Nz)

# ---- crop window around the segment ----
Wmm = 4.5e-3
ix = np.where(np.abs(xo - x0) <= Wmm/2)[0]
iy = np.where(np.abs(yo - y0) <= Wmm/2)[0]
xa, xb, ya, yb = ix[0], ix[-1]+1, iy[0], iy[-1]+1

stack = np.empty((Nz, yb-ya, xb-xa), dtype=np.float32)
for i, dz in enumerate(dz_list):
    stack[i] = reconstruct(dz)[ya:yb, xa:xb]

# global normalization -> preserves "where it's brightest" cue across z
stack16 = (np.clip(stack/stack.max(), 0, 1)*65535).astype(np.uint16)

dz_um = (dz_list[1]-dz_list[0])*1e6
tifffile.imwrite('line_zstack.tif', stack16, imagej=True,
                 resolution=(1/(dxo*1e6), 1/(dyo*1e6)),
                 metadata={'spacing': dz_um, 'unit': 'um', 'axes': 'ZYX'})

# ---- verification: predicted in-focus point per plane ----
print(f"stack: {Nz} planes, {stack16.shape[2]}x{stack16.shape[1]} px, "
      f"xy pitch {dxo*1e6:.2f} um, z step {dz_um:.1f} um")
print("dz[mm]  -> in-focus point should be at (x',y') [mm]")
for dz in dz_list[::12]:
    sf = (dz - z0)/np.sin(psi)                 # arclength of the in-focus point
    xf = x0 + sf*np.cos(psi)*np.cos(theta)
    yf = y0 + sf*np.cos(psi)*np.sin(theta)
    print(f"  {dz*1e3:+5.2f}  ->  ({xf*1e3:+5.2f}, {yf*1e3:+5.2f})")

# ---- quick preview montage (6 planes) ----
sel = np.linspace(0, Nz-1, 6).astype(int)
fig, ax = plt.subplots(1, 6, figsize=(18, 3.2))
ext = [xo[xa]*1e3, xo[xb-1]*1e3, yo[yb-1]*1e3, yo[ya]*1e3]
for k, i in enumerate(sel):
    ax[k].imshow((stack[i]/stack.max())**0.4, cmap='inferno', extent=ext, aspect='equal')
    ax[k].set_title(f'dz={dz_list[i]*1e3:+.2f} mm'); ax[k].set_xlabel("x' [mm]")
ax[0].set_ylabel("y' [mm]")
plt.tight_layout()
plt.savefig('preview.png', dpi=120, bbox_inches='tight')
print("saved -> line_zstack.tif , preview.png")