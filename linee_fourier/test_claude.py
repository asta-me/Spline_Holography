"""
Analytic line-segment CGH in the FOURIER regime (6 DOF).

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

encode = 'complex'                 # 'complex' (validate geometry) or 'phase_only'

# --- Physical parameters ---
lam    = 532e-9          # wavelength [m]
dx     = 8e-6            # SLM pixel pitch [m]
Nx, Ny = 1080, 1080      # SLM resolution (Holoeye PLUTO 2.1)
f      = 200e-3          # Fourier lens focal length [m]

# --- Target line (6 DOF) ---
x0, y0, z0 = 1.5e-3, 0.0, 0.0      # center: transverse + axial [m]
theta = np.deg2rad(0.0)            # in-plane tilt (angle between line and x-axis in xy-plane)
psi   = np.deg2rad(0.0)            # out-of-plane tilt (psi=0 -> planar segment)
L     = 5.0e-3                     # segment length [m]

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
    # Semplice FFT senza zero padding , da ri
    defocus = np.exp(1j*(np.pi*dz/(lam*f**2))*R2)     # refocus plane dz into focus
    Ff = sfft.fftshift(sfft.fft2(sfft.ifftshift(U*defocus), norm='ortho'))

    ## Zero padding to double dimensions
    # Ny_orig, Nx_orig = U.shape
    # Ny_pad, Nx_pad = 2*Ny_orig, 2*Nx_orig
    
    # pad_y = (Ny_pad - Ny_orig) // 2
    # pad_x = (Nx_pad - Nx_orig) // 2
    
    # U_padded = np.pad(U, ((pad_y, Ny_pad - Ny_orig - pad_y), 
    #                         (pad_x, Nx_pad - Nx_orig - pad_x)), 'constant')
    
    # # Create grids for padded dimensions
    # x_pad = (np.arange(Nx_pad) - Nx_pad/2) * dx
    # y_pad = (np.arange(Ny_pad) - Ny_pad/2) * dx
    # X_pad, Y_pad = np.meshgrid(x_pad, y_pad)
    # R2_pad = X_pad**2 + Y_pad**2
    
    # # Apply defocus quadrature
    # quad = np.exp(1j*(np.pi*dz/(lam*f**2))*R2_pad)
    
    # # Propagate and compute intensity
    # Ff = sfft.fftshift(sfft.fft2(sfft.ifftshift(U_padded*quad), norm='ortho'))
    return np.abs(Ff)**2

# ----------------------------- in-plane measurement -----------------------------
def measure_inplane(I):
    """
    Estimate in-plane orientation and length of the reconstructed line.

    Steps:
    1) Keep only a square ROI around the expected center (x0, y0).
    2) Threshold bright pixels in that ROI.
    3) Run intensity-weighted PCA on pixel coordinates.
    4) Use principal axis for angle, and span of projections for length.
    """
    # ROI half-size in Fourier-plane coordinates [m].
    half = 1.4*L

    # Boolean mask of a square window centered at (x0, y0).
    cmask = (np.abs(xo - x0)[None, :] < half) & (np.abs(yo - y0)[:, None] < half)

    # Keep only ROI intensity; suppress everything else.
    Im = np.where(cmask, I, 0.0)

    # Bright-pixel selection threshold (8% of ROI peak).
    thr = 0.08*Im.max()
    rr, cc = np.where(Im > thr)

    # Intensity weights and physical coordinates of selected pixels.
    w = Im[rr, cc]
    px = xo[cc]
    py = yo[rr]

    # Intensity-weighted centroid.
    mx = np.average(px, weights=w)
    my = np.average(py, weights=w)

    # Weighted covariance -> eigenvector with largest eigenvalue = main line axis.
    cov = np.cov(np.vstack([px-mx, py-my]), aweights=w)
    _, vec = np.linalg.eigh(cov)
    dvec = vec[:, -1]

    # Axis angle in degrees, wrapped to [0, 180).
    ang = np.rad2deg(np.arctan2(dvec[1], dvec[0])) % 180

    # Project points on principal axis; span gives line length estimate.
    proj = (px-mx)*dvec[0] + (py-my)*dvec[1]
    length = proj.max() - proj.min()

    # Return: angle [deg], length [m], centroid (mx, my) [m].
    return ang, length, (mx, my)

# ----------------------------- xi-z cross section --------------------------------
def xiz_section(U, n_dz=41, n_xi=400):
    span_z = max(1.2*abs(0.5*L*c), 1.0*lam*f**2/((Nx*dx/2)**2))  # >= ~1 DOF
    dz_list = np.linspace(z0-span_z, z0+span_z, n_dz)
    Lt = L*np.cos(psi)                                # in-plane projected length
    xi = np.linspace(-0.7*Lt, 0.7*Lt, n_xi)
    sx = x0 + xi*np.cos(theta); sy = y0 + xi*np.sin(theta)
    cols = sx/dxo + Nx/2;  rows = sy/dyo + Ny/2
    img = np.zeros((n_dz, n_xi))
    for i, dz in enumerate(dz_list):
        I = reconstruct(U, dz)
        img[i] = map_coordinates(I, [rows, cols], order=1)
    return xi, dz_list, img

# ----------------------------- run -----------------------------
U = line_field()
I0 = reconstruct(U, z0)
ang, length, ctr = measure_inplane(I0)
xi, dz_list, sec = xiz_section(U)

# recover psi: for each xi-column, the in-focus plane is z = z0 + xi*tan(psi)
col_max = sec.max(axis=0)
keep = col_max > 0.2*col_max.max()                  # strong-signal columns only
z_focus = dz_list[np.argmax(sec, axis=0)]
sl = np.polyfit(xi[keep], z_focus[keep], 1)[0]      # = tan(psi)
psi_meas = np.rad2deg(np.arctan(sl))

print("================ VALIDATION ================")
print(f"encoding                : {encode}")
print(f"in-plane angle  target  : {np.rad2deg(theta):6.2f} deg")
print(f"in-plane angle  measured: {ang:6.2f} deg")
print(f"length  target (L*cosψ) : {1e3*L*np.cos(psi):6.3f} mm")
print(f"length  measured        : {1e3*length:6.3f} mm")
print(f"elevation ψ target      : {np.rad2deg(psi):6.2f} deg")
print(f"elevation ψ measured    : {psi_meas:6.2f} deg")
print(f"Fourier-plane pitch     : {1e6*dxo:.2f} x {1e6*dyo:.2f} um")
print(f"axial DOF (~λ/NA²)       : {1e3*lam*f**2/((Nx*dx/2)**2):.3f} mm")

# ----------------------------- plots -----------------------------
fig1, ax1 = plt.subplots(figsize=(6.0, 6.0), constrained_layout=True)
ax1.imshow(np.angle(U), cmap='twilight', aspect='equal',
           extent=[x[0]*1e3, x[-1]*1e3, y[-1]*1e3, y[0]*1e3])
ax1.set_title('SLM phase  arg(U)')
ax1.set_xlabel('x [mm]')
ax1.set_ylabel('y [mm]')

fig2, ax2 = plt.subplots(figsize=(6.0, 6.0), constrained_layout=True)
ax2.imshow(I0**0.4, cmap='inferno', aspect='equal',
           extent=[xo[0]*1e3, xo[-1]*1e3, yo[-1]*1e3, yo[0]*1e3])
ax2.set_title(f'Fourier plane (dz={z0*1e3:.1f}mm)\nθ={ang:.1f}°  L={length*1e3:.2f}mm')
ax2.set_xlabel("x' [mm]")
ax2.set_ylabel("y' [mm]")

fig3, ax3 = plt.subplots(figsize=(10.0, 2.5), constrained_layout=True)
ax3.imshow(sec**0.4, cmap='inferno', aspect='auto',
           extent=[xi[0]*1e3, xi[-1]*1e3, dz_list[-1]*1e3, dz_list[0]*1e3])
ax3.set_title(f'ξ–z section (out-of-plane tilt)\nψ_meas={psi_meas:.1f}°')
ax3.set_xlabel('ξ along line [mm]')
ax3.set_ylabel('dz [mm]')

fig4, ax4 = plt.subplots(figsize=(6.0, 6.0), constrained_layout=True)
ax4.imshow(np.abs(U), cmap='inferno', aspect='equal',
           extent=[x[0]*1e3, x[-1]*1e3, y[-1]*1e3, y[0]*1e3])
ax4.set_title('Amplitude of the line on the SLM plane')
ax4.set_xlabel('x [mm]')
ax4.set_ylabel('y [mm]')


plt.show()