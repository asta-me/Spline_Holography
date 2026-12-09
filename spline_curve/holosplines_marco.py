"""
Holosplines v3, tentativo di marco

"""
#%%
import numpy as np
import matplotlib.pyplot as plt
from numpy.fft import fft2, fftshift, fftfreq
from skimage.transform import resize, rotate
from scipy.integrate import cumulative_trapezoid
import tifffile

#%% System parameters
res = 1080 # Resolution of the simulation
d = 8 * 1e-6 #Pixel size
lam = 532 * 1e-9 #wavelength
gauss_sigma = 3 * 1e-3 #Beam waist of the illumination
gauss_sigma = 3 #Beam waist of the illumination
# gauss_sigma = 1 * 1e-3 #Beam waist of the illumination
active_radius = 2.56 * 1e-3 #radius of pupil hard cut
active_radius = d*res/2 

#%% Coordinates of each pixel at the SLM plane, in 1D and 2D
slm_coords_1d = d * (np.arange(res) - res/2)   # Changed linspace to arange.
slm_coords_x, slm_coords_y = np.meshgrid(slm_coords_1d, slm_coords_1d)
# List of pixels within the pupil aperture, in 1D and 2D
active_area = np.where(slm_coords_x ** 2 + slm_coords_y ** 2 < active_radius**2)
active_segment = np.where(np.abs(slm_coords_1d) < active_radius)
# Array with the light intensity at the SLM
pupil_I = np.zeros((res, res))
pupil_I[active_area] = np.exp(-(slm_coords_x ** 2 + slm_coords_y ** 2) / gauss_sigma**2)[active_area]

#%% Linear coordinate along a single spline segment: the uncommented line compensates for non-uniform illumination,
# switching to the uncommented one doesn't correct.
# In both cases s goes from -1 to 1 within the hard edge aperture
s = -1 + np.cumsum(np.sum(pupil_I**2,axis=0)/np.sum(pupil_I**2)*2)
# s = slm_coords_1d / active_radius


#%% Functions
def propagate(field,d,res,z):
    freqs = fftshift(fftfreq(res, d))
    coords_1d = lam * z * freqs
    field_curved = field * np.exp(1j * (np.pi / (lam * z)) * (slm_coords_x ** 2 + slm_coords_y ** 2))
    return fftshift(fft2(fftshift(field_curved)))/(lam * z), coords_1d

def plot_spline(spline):
    spl_x = spline[0, :]
    spl_y = spline[1, :]
    spl_z = spline[2, :]
    fig = plt.figure(figsize=(13, 5))

    # Vista 3D
    ax1 = fig.add_subplot(131, projection='3d')
    ax1.plot(spl_x * 1e3, spl_y * 1e3, spl_z * 1e3,
            color='royalblue', linewidth=1.5)
    ax1.set_xlabel('x [mm]')
    ax1.set_ylabel('y [mm]')
    ax1.set_zlabel('z [mm]')
    ax1.set_title('Vista 3D')
    ax1.set_box_aspect([1, 1, 3])

    # Proiezione x-y (piano del SLM)
    ax2 = fig.add_subplot(132)
    ax2.plot(spl_x * 1e3, spl_y * 1e3, color='royalblue', linewidth=1)
    ax2.set_xlabel('x [mm]')
    ax2.set_ylabel('y [mm]')
    ax2.set_title('Proiezione x–y')
    ax2.set_aspect('equal')
    ax2.grid(True, alpha=0.3)

    # Proiezione x-z (profondità)
    ax3 = fig.add_subplot(133)
    ax3.plot(spl_x * 1e3, spl_z * 1e3, color='tomato', linewidth=1)
    ax3.set_xlabel('x [mm]')
    ax3.set_ylabel('z [mm]')
    ax3.set_title('Proiezione x–z (profondità)')
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('spline_3d.png', dpi=150)
    plt.show()

def spline_to_phase_1(spline):
    # Split the spline back in three separate arrays (have i already mentioned this is bad code?)
    x_1 = spline[0, :]
    y_1 = spline[1, :]
    z = spline[2, :]
    # compute the average angle in the x-y plane along the curve, and rotate the coordinates so that the spline is as
    #horizontal as possible

    avg_angle = np.arctan2(y_1[-1]-y_1[0],x_1[-1]-x_1[0])
    x = x_1*np.cos(-avg_angle) - y_1*np.sin(-avg_angle)
    y = x_1*np.sin(-avg_angle) + y_1*np.cos(-avg_angle)

    plt.plot(x_1,y_1)
    plt.plot(x,y)
    plt.axis('equal')
    plt.show()
    # The depth contribution, for each vertical slice add a quadratic component inversely proportional to z
    # I need to rescale the actual y step with the cosine of the local angle between the spline and the x axis
    angle = np.arctan2(np.gradient(y),np.gradient(s*slm_coords_1d[np.argmin(np.abs(slm_coords_1d-active_radius))]))
    # out_phase=(-np.pi / (lam * z))[None,:]*(slm_coords_y*np.cos(angle))**2
    out_phase=(-np.pi / (lam * z))[None,:]*(slm_coords_y)**2 #Io non compenso per questo coseno che non ho capito.

    # # The y shift component, linear contribution proportional to y/z at each vertical slice
    out_phase+=-(2*np.pi/lam*y/z)[None,:]*slm_coords_y

    # The x component, proportional to the primitive of (x-x_slm)/z
    out_phase+=(2*np.pi/lam*(cumulative_trapezoid((x-slm_coords_1d)/z,slm_coords_1d,initial=0)))[None,:]

    # rotate the phase pattern, and therefore the spline segment, back to the intended position
    # out_phase=rotate(out_phase, np.degrees(avg_angle), mode="edge") #old
    field_real = rotate(np.cos(out_phase), np.degrees(avg_angle), mode="edge")
    field_imag = rotate(np.sin(out_phase), np.degrees(avg_angle), mode="edge")
    out_phase  = np.angle(field_real + 1j * field_imag)
    

    return out_phase

def spline_segmentation_1(x, y, z, angle_thresh=np.radians(41)):
    n_points = len(x)
    out_splines = []
    out_ints = []

    dx = np.gradient(x)
    dy = np.gradient(y)
    norm = np.sqrt(dx**2 + dy**2)
    dx_n = dx / norm
    dy_n = dy / norm

    start = 0
    while start < n_points:
        end = n_points

        for k in range(start, n_points):
            cos_angle = abs(dx_n[k]*dx_n[start] + dy_n[k]*dy_n[start])
            if cos_angle < np.cos(angle_thresh):
                end = k
                break

        if end <= start:
            end = start + 2

        seg_len = end - start
        old_s = np.arange(0, seg_len, 1)
        new_s = s * seg_len / 2 + seg_len / 2

        out_spline = np.zeros((3, res))
        out_spline[0] = np.interp(new_s, old_s, x[start:end])
        out_spline[1] = np.interp(new_s, old_s, y[start:end])
        out_spline[2] = np.interp(new_s, old_s, z[start:end])

        out_splines.append(out_spline)
        out_ints.append(seg_len)
        start = end

    print(f"Segmenti generati: {len(out_splines)}")
    for j, (spl, n) in enumerate(zip(out_splines, out_ints)):
        print(f"  seg {j+1}: {n} punti, z=[{spl[2].min():.3f}, {spl[2].max():.3f}] m")

    return out_splines, out_ints

#%% Single spline segment — test su un segmento solo

# Spline semplice: linea retta obliqua a z costante — caso ideale
# 1. Retta orizzontale, z costante — caso ideale assoluto
spl_x = 1.4 * s * (d*res/2)
spl_y = np.zeros(res)
spl_z = np.ones(res) * 0.7

# 2. Retta obliqua in x-y, z costante
spl_x = 1.4 * s * (d*res/2)
spl_y = 0.001 + 0.5 * spl_x
spl_z = np.ones(res) * 0.7

# 3. Retta orizzontale, z variabile linearmente
spl_x = 1.4 * s * (d*res/2)
spl_y = np.zeros(res)
spl_z = 0.5 + 0.4 * (s + 1)

# 4. Retta obliqua, z variabile linearmente
spl_x = 1.4 * s * (d*res/2)
spl_y = 0.001 + 0.5 * spl_x
spl_z = 0.5 + 0.4 * (s + 1)

# 5. Arco piccolo (20°), z costante
arco = 20
raggio = 0.02
# raggio = 0.005
spl_x = raggio * np.cos(np.linspace(-np.radians(arco/2), np.radians(arco/2), res))
spl_y = raggio * np.sin(np.linspace(-np.radians(arco/2), np.radians(arco/2), res))
spl_z = np.ones(res) * 0.7

# # 6. Arco grande (90°), z costante
# spl_x = 0.003 * np.cos(np.linspace(-np.radians(45), np.radians(45), res))
# spl_y = 0.003 * np.sin(np.linspace(-np.radians(45), np.radians(45), res))
# spl_z = np.ones(res) * 0.7

# # 7. Arco piccolo (20°), z variabile
# spl_x = 0.003 * np.cos(np.linspace(-np.radians(10), np.radians(10), res))
# spl_y = 0.003 * np.sin(np.linspace(-np.radians(10), np.radians(10), res))
# spl_z = 0.5 + 0.4 * (s + 1)

spline = np.stack([spl_x, spl_y, spl_z])
plot_spline(spline)

#%% Calcolo fase e propagazione
phase = spline_to_phase_1(spline)
test  = pupil_I * np.exp(1j * phase)

plt.imshow(phase % (2*np.pi), extent=[-d*res/2, d*res/2, -d*res/2, d*res/2], cmap='hsv')
plt.plot(active_radius*np.cos(np.linspace(0,2*np.pi,1000)),
         active_radius*np.sin(np.linspace(0,2*np.pi,1000)), color='r')
plt.title('Fase — segmento singolo')
plt.show()

stack = np.zeros((20, res, res))
for i, idx in enumerate(np.linspace(0, res-1, 20, dtype=int)):
    z   = spl_z[idx]
    out = propagate(test, d, res, z)
    if i == 0:
        x_min, x_max = out[1][0], out[1][-1]
        stack[i] = np.abs(out[0])**2 / np.max(np.abs(out[0])**2)
    else:
        start = np.argmin((out[1] - x_min)**2)
        stop  = np.argmin((out[1] - x_max)**2)
        temp  = resize((np.abs(out[0])**2)[start:stop, start:stop], (res, res))
        stack[i] = temp / np.max(temp)
    scale = (res - 1) / (x_max - x_min)
    px = int(( spl_x[idx] - x_min) * scale)
    py = int((-spl_y[idx] - x_min) * scale)
    yy, xx = np.ogrid[:res, :res]
    ring = np.abs(np.sqrt((xx-px)**2 + (yy-py)**2) - 8) < 1.5
    stack[i][ring] = stack[i].max()
tifffile.imwrite("Propagazione.tif", stack.astype("float32"))
