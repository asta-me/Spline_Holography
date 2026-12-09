"""
Linea piatta a 6 GDL, pupilla circolare, phase-only.
Tutto il flattening = DUE cumsum su g. Il TILT entra solo nella riga di g.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy import fft as sfft
from scipy.ndimage import map_coordinates

# --- parametri fisici ---
lam, dx, f = 532e-9, 8e-6, 150e-3
Nx, Ny = 1080, 1080
x = (np.arange(Nx)-Nx/2)*dx; y = (np.arange(Ny)-Ny/2)*dx
X, Y = np.meshgrid(x, y); R2 = X**2 + Y**2
k1, k2 = 2*np.pi/(lam*f), np.pi/(lam*f**2)
rho = 0.49*Nx*dx
illum = (R2 <= rho**2).astype(float)            # pupilla circolare uniforme
Nxp, Nyp = 2*Nx, 2*Ny
dxo, dyo = lam*f/(Nxp*dx), lam*f/(Nyp*dx)
xo = (np.arange(Nxp)-Nxp/2)*dxo
yo = (np.arange(Nyp)-Nyp/2)*dyo

def line_field_flat(x0, y0, z0, theta, psi, L):
    a = np.cos(psi)*np.cos(theta)
    b = np.cos(psi)*np.sin(theta)
    c = np.sin(psi)

    # (A) coordinata lungo la linea sull'SLM.  IL TILT ENTRA QUI E SOLO QUI ( -k2*c*R2 )
    g    = k1*(a*X + b*Y) - k2*c*R2
    Phi0 = k1*(x0*X + y0*Y) - k2*z0*R2          # centro/posizione

    m = illum > 0
    # (B) PRIMA cumsum: energia -> mappa equalizzante t(g)   (legge g -> auto-tiltata)
    D, edges = np.histogram(g[m], bins=512, weights=illum[m]**2)
    gc  = 0.5*(edges[1:] + edges[:-1])
    cdf = np.cumsum(D); cdf /= cdf[-1]
    t_g = L*(cdf - 0.5)

    # (C) SECONDA cumsum: fase di shaping  Psi(g) = ∫ t(g) dg
    Psi_g = np.concatenate([[0], np.cumsum(0.5*(t_g[1:]+t_g[:-1])*np.diff(gc))])
    Psi   = np.interp(g, gc, Psi_g)

    # (D) campo sull'SLM, phase-only
    return illum*np.exp(1j*(Phi0 + Psi))

def reconstruct(field, dz=0.0):
    quad = np.exp(1j*(np.pi*dz/(lam*f**2))*R2)
    field_q = field*quad
    py, px = field_q.shape[0]//2, field_q.shape[1]//2
    field_pad = np.pad(field_q, ((py, py), (px, px)), mode='constant')
    return np.abs(sfft.fftshift(sfft.fft2(sfft.ifftshift(field_pad), norm='ortho')))**2

def infocus_profile(theta, psi, L, n=500):
    c = np.sin(psi); a = np.cos(psi)*np.cos(theta); b = np.cos(psi)*np.sin(theta)
    field = line_field_flat(0,0,0, theta, psi, L)
    t = np.linspace(-0.55*L, 0.55*L, n)
    if abs(c) < 1e-6:
        I = reconstruct(field); 
        p = map_coordinates(I, [(b*t)/dyo+Nyp/2, (a*t)/dxo+Nxp/2], order=1)
    else:
        dz = np.linspace(c*-0.55*L, c*0.55*L, 41)
        stk = np.array([reconstruct(field, z) for z in dz]); p = np.empty(n)
        for i, tt in enumerate(t):
            iz = np.argmin(np.abs(dz - c*tt))
            p[i] = map_coordinates(stk[iz], [[b*tt/dyo+Nyp/2],[a*tt/dxo+Nxp/2]], order=1)[0]
    return t, p/p.max()

# verifica: stessa funzione, planare vs tiltata
plt.figure(figsize=(11,4))
for psi_deg, col in [(0,'tab:green'), (35,'tab:red')]:
    t, p = infocus_profile(np.deg2rad(20), np.deg2rad(psi_deg), 4e-3)
    cv = p[np.abs(t)<0.42*4e-3].std()/p[np.abs(t)<0.42*4e-3].mean()
    plt.plot(t*1e3, p, col, label=f'psi={psi_deg}°  (CV={cv:.2f})', alpha=.8)
plt.xlabel('t lungo la linea [mm]'); plt.ylabel('intensità in-fuoco (norm.)')
plt.title('Stessa funzione, solo c=sin(psi) cambia: planare vs tiltata'); plt.legend(); plt.grid(alpha=.3)
plt.tight_layout(); 
plt.show()

# profilo 2D ricostruito (stessa finestra per confronto coerente)
theta = np.deg2rad(20)
L = 4e-3
I0 = reconstruct(line_field_flat(0, 0, 0, theta, np.deg2rad(0), L), dz=0.0)
I35 = reconstruct(line_field_flat(0, 0, 0, theta, np.deg2rad(60), L), dz=0.0)

crop = 2.6e-3
ix = np.where(np.abs(xo) <= crop)[0]
iy = np.where(np.abs(yo) <= crop)[0]
x0i, x1i = ix[0], ix[-1] + 1
y0i, y1i = iy[0], iy[-1] + 1
ext = [xo[x0i]*1e3, xo[x1i-1]*1e3, yo[y1i-1]*1e3, yo[y0i]*1e3]

fig2, ax2 = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
im0 = ax2[0].imshow((I0[y0i:y1i, x0i:x1i]/I0.max())**0.4, cmap='inferno', extent=ext, aspect='equal')
im1 = ax2[1].imshow((I35[y0i:y1i, x0i:x1i]/I35.max())**0.4, cmap='inferno', extent=ext, aspect='equal')
ax2[0].set_title('2D reconstruction, psi=0 deg')
ax2[1].set_title('2D reconstruction, psi=35 deg')
for a_ in ax2:
    a_.set_xlabel("x' [mm]")
    a_.set_ylabel("y' [mm]")
fig2.colorbar(im0, ax=ax2[0], fraction=0.046, pad=0.04)
fig2.colorbar(im1, ax=ax2[1], fraction=0.046, pad=0.04)
plt.show()
print("ok")