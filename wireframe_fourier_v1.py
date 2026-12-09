"""
Analytic line CGH in the FOURIER regime (6 DOF).

Target line:  R(t) = C + t*d ,  t in [-L/2, L/2]
  C = (x0, y0, z0)   center  (X,Y transverse [m], Z axial offset from focal plane [m])
  d = (a, b, c)      unit direction in 3D reconstruction space
  L                  length [m]

SLM field (uniform weighting -> closed form sinc):
  U_slm(x,y) = L * exp(i*Phi0) * sinc( (L/2) * g )
  Phi0 = (2π/λf)(x0 x + y0 y) - (π z0 /λf²) r²
  g    = (2π/λf)(a  x + b  y) - (π c  /λf²) r²
  sinc(s) = sin(s)/s
"""
#%%
import numpy as np
import matplotlib.pyplot as plt
from scipy import fft as sfft
from scipy.ndimage import map_coordinates

# 'complex' valida la soluzione, 'phase_only' solo la fase
encode = 'complex'                 

# --- Physical parameters ---
lam    = 532e-9          # wavelength [m]
dx     = 8e-6            # SLM pixel pitch [m]
Nx, Ny = 1080, 1080      # SLM resolution (Holoeye PLUTO 2.1)
f      = 200e-3          # Fourier lens focal length [m]

# --- Target line (6 DOF) ---
x0, y0, z0 = 1e-3, 0.0, 0.0        # center: transverse + axial [m]
theta = np.deg2rad(60.0)            # in-plane tilt (angle between line and x-axis in xy-plane)
psi   = np.deg2rad(60.0)            # out-of-plane tilt (psi=0 -> planar segment)
L     = 2.0e-3                     # segment length [m]

# Direction unit vector
a = np.cos(psi)*np.cos(theta)
b = np.cos(psi)*np.sin(theta)
c = np.sin(psi)

# --- Grids ---
x = (np.arange(Nx) - Nx/2) * dx
y = (np.arange(Ny) - Ny/2) * dx
X, Y = np.meshgrid(x, y)            # shape (Ny, Nx)
R2 = X**2 + Y**2

# Fourier-plane sampling (Nx can be != Ny)
dxo = lam*f/(Nx*dx)
dyo = lam*f/(Ny*dx)
xo = (np.arange(Nx) - Nx/2) * dxo
yo = (np.arange(Ny) - Ny/2) * dyo

# Il kernel di partenza è quello di un punto  che si calcola con fase
# shift:   2π/λf*(x*xo + y*yo) = k1*(x*xo + y*yo) 
# defocus: π/λf² * z0 * R2 = k2* z0 * R2
# Quindi salvo queste costanti
k1 = 2*np.pi/(lam*f)
k2 = np.pi/(lam*f**2)

def usinc(s):
    # numpy sinc is normalized -> we need sin(x)/x
    return np.sinc(s/np.pi)        

#%% --- Analytic SLM field ---
def line_field():
    # Complex Fourier transofrm of a line
    # Check for sign + or - in the defocus.
    Phi0 = k1 * (x0*X + y0*Y) - k2 * z0 * R2
    g    = k1 * (a *X + b *Y) - k2 * c * R2
    U = L * np.exp(1j * Phi0) * usinc(0.5*L*g)
    if encode == 'phase_only':
        U = np.exp(1j*np.angle(U))
    return U

# --- Reconstruction at axial offset dz ---
def reconstruct(U, dz=0.0):
    # Reconstruct intensity
    # Semplice FFT senza zero padding , da ri
    defocus = np.exp(1j*(np.pi*dz/(lam*f**2))*R2)     # refocus plane dz into focus
    Ff = sfft.fftshift(sfft.fft2(sfft.ifftshift(U*defocus), norm='ortho'))
    return np.abs(Ff)**2

# --- Run ---
U = line_field()
I0 = reconstruct(U, z0)


# ----------------------------- plots -----------------------------

plt.figure()
plt.imshow(I0, cmap='inferno', aspect='equal',
           extent=[xo[0]*1e3, xo[-1]*1e3, yo[-1]*1e3, yo[0]*1e3])
plt.title('Intensity of the reconstructed line')
plt.colorbar()
plt.xlabel('x [mm]')
plt.ylabel('y [mm]')

plt.figure()
plt.imshow(np.abs(U), cmap='inferno', aspect='equal',
           extent=[x[0]*1e3, x[-1]*1e3, y[-1]*1e3, y[0]*1e3])
plt.title('Abs of the line on the SLM plane')
plt.colorbar()
plt.xlabel('x [mm]')
plt.ylabel('y [mm]')

plt.figure()
plt.imshow(np.angle(U), cmap='bwr', aspect='equal',
           extent=[x[0]*1e3, x[-1]*1e3, y[-1]*1e3, y[0]*1e3])
plt.title('Angle of the line on the SLM plane')
plt.colorbar()
plt.xlabel('x [mm]')
plt.ylabel('y [mm]')
plt.show()