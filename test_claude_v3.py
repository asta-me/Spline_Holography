"""
Axial behaviour of the chirp-spread line (phase-only, realistic illumination).

The quadratic chirp phi(t)=chi/2 t^2 puts a 1D quadratic phase along the segment,
so the line acts like a cylindrical lens *along its own length*: on propagation it
contracts toward a point-caustic at dz ~ +/- 2*pi/(lam*chi). We check (a) the near
focus behaviour (does the segment stay a clean segment within the DOF?) and (b) the
far behaviour (where/whether it collapses to a point).
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import fft as sfft
from scipy.special import fresnel
from scipy.ndimage import map_coordinates

# ---- params ----
lam, dx, f = 532e-9, 8e-6, 200e-3
Nx, Ny = 1080, 1080
x0, y0, z0 = 2.5e-3, 0.0, 0.0
theta, psi, L = np.deg2rad(0.0), np.deg2rad(0.0), 2.5e-3
spread = 1.0

a = np.cos(psi)*np.cos(theta); b = np.cos(psi)*np.sin(theta); c = np.sin(psi)
x = (np.arange(Nx)-Nx/2)*dx; y = (np.arange(Ny)-Ny/2)*dx
X, Y = np.meshgrid(x, y); R2 = X**2+Y**2
dxo, dyo = lam*f/(Nx*dx), lam*f/(Ny*dx)
xo = (np.arange(Nx)-Nx/2)*dxo; yo = (np.arange(Ny)-Ny/2)*dyo
k1, k2 = 2*np.pi/(lam*f), np.pi/(lam*f**2)
A_illum = np.exp(-R2/(0.40*Nx*dx)**2)
#oppure
A_illum = 1


# ---- chirp field (Fresnel closed form) ----
Phi0 = k1*(x0*X+y0*Y) - k2*z0*R2
g = k1*(a*X+b*Y) - k2*c*R2
gmax = np.max(np.abs(g)); chi = spread*2*gmax/L
s = np.sqrt(chi/np.pi)
S1,C1 = fresnel(s*(-L/2+g/chi)); S2,C2 = fresnel(s*(L/2+g/chi))
Udes = np.exp(1j*Phi0)*np.exp(-1j*g**2/(2*chi))*np.sqrt(np.pi/chi)*((C2-C1)+1j*(S2-S1))
field = A_illum*np.exp(1j*np.angle(Udes))          # phase-only, realistic

dz_collapse = 2*np.pi/(lam*chi)
print(f"chi = {chi:.3e}  ->  predicted point-caustic at dz ~ +/-{1e3*dz_collapse:.1f} mm")
print(f"axial DOF (~lam/NA^2) = {1e3*lam*f**2/((Nx*dx/2)**2):.3f} mm")

def reconstruct(dz):
    quad = np.exp(1j*(np.pi*dz/(lam*f**2))*R2)
    return np.abs(sfft.fftshift(sfft.fft2(sfft.ifftshift(field*quad), norm='ortho')))**2

def line_profile(I, half=1.3*L, n=500, perp=2):
    xi = np.linspace(-half, half, n)
    prof = np.zeros(n)
    for d in range(-perp, perp+1):
        sx = x0 + xi*np.cos(theta) - d*dxo*np.sin(theta)
        sy = y0 + xi*np.sin(theta) + d*dyo*np.cos(theta)
        prof += map_coordinates(I, [sy/dyo+Ny/2, sx/dxo+Nx/2], order=1)
    return xi, prof

def xiz(dz_list):
    img = []
    for dz in dz_list:
        xi, p = line_profile(reconstruct(dz))
        img.append(p)
    return xi, np.array(img)

# near range (within a few DOF) and wide range (out to the caustic)
dz_near = np.linspace(-2e-3, 2e-3, 61)
dz_wide = np.linspace(-1.3*dz_collapse, 1.3*dz_collapse, 81)
xi, sec_near = xiz(dz_near)
_,  sec_wide = xiz(dz_wide)

# quantify near-focus: line length (>10% max) and peak vs dz
length = np.array([ (xi[p>0.1*p.max()].max()-xi[p>0.1*p.max()].min()) if p.max()>0 else 0
                    for p in sec_near ])
peak = sec_near.max(axis=1); peak /= peak.max()

# ---- figure ----
fig, ax = plt.subplots(2, 2, figsize=(13, 8.5))
ax[0,0].imshow(sec_near.T**0.4, cmap='inferno', aspect='auto', origin='lower',
               extent=[dz_near[0]*1e3, dz_near[-1]*1e3, xi[0]*1e3, xi[-1]*1e3])
ax[0,0].set_title('near focus: ξ–z (chirp, phase-only)')
ax[0,0].set_xlabel('dz [mm]'); ax[0,0].set_ylabel('ξ along line [mm]')

ax[0,1].imshow(sec_wide.T**0.4, cmap='inferno', aspect='auto', origin='lower',
               extent=[dz_wide[0]*1e3, dz_wide[-1]*1e3, xi[0]*1e3, xi[-1]*1e3])
ax[0,1].axvline(dz_collapse*1e3, color='c', ls='--', lw=1)
ax[0,1].axvline(-dz_collapse*1e3, color='c', ls='--', lw=1)
ax[0,1].set_title('wide range: collapse to a point-caustic')
ax[0,1].set_xlabel('dz [mm]'); ax[0,1].set_ylabel('ξ along line [mm]')

ax[1,0].plot(dz_near*1e3, length*1e3, color='tab:orange')
ax[1,0].set_title('line length vs dz (near)'); ax[1,0].set_xlabel('dz [mm]')
ax[1,0].set_ylabel('length [mm]'); ax[1,0].axhline(L*1e3, color='gray', ls=':')
ax[1,0].grid(alpha=0.3)

ax[1,1].plot(dz_near*1e3, peak, color='tab:red')
ax[1,1].set_title('peak intensity vs dz (near)'); ax[1,1].set_xlabel('dz [mm]')
ax[1,1].set_ylabel('peak (norm.)'); ax[1,1].grid(alpha=0.3)

plt.tight_layout()
plt.show()
# plt.savefig('/home/claude/fourier_line_axial.png', dpi=130, bbox_inches='tight')

print(f"length at dz=0      : {1e3*length[len(length)//2]:.3f} mm (target {1e3*L:.3f})")
print(f"length variation +/-1mm: {1e3*length[np.argmin(np.abs(dz_near+1e-3))]:.3f} .. "
      f"{1e3*length[np.argmin(np.abs(dz_near-1e-3))]:.3f} mm")
# print("saved -> fourier_line_axial.png")