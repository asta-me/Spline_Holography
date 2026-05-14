#%% Test distribuzioni di pupilla
import numpy as np
import matplotlib.pyplot as plt
from numpy.fft import fft2, fftshift, fftfreq
from skimage.transform import resize, rotate
from scipy.integrate import cumulative_trapezoid

#%% System parameters
res = 1080
d = 8 * 1e-6
lam = 532 * 1e-9
gauss_sigma = 3 * 1e-3
active_radius = 0.8*d*res/2

slm_coords_1d = d * (np.arange(res) - res/2)
slm_coords_x, slm_coords_y = np.meshgrid(slm_coords_1d, slm_coords_1d)

#%% Functions
def propagate(field, z):
    freqs = fftshift(fftfreq(res, d))
    coords_1d = lam * z * freqs
    field_curved = field * np.exp(1j * (np.pi / (lam * z)) * (slm_coords_x**2 + slm_coords_y**2))
    return fftshift(fft2(fftshift(field_curved))) / (lam * z), coords_1d

def make_s(pupil_I):
    return -1 + np.cumsum(np.sum(pupil_I**2, axis=0) / np.sum(pupil_I**2) * 2)

def spline_to_phase(spline, s):
    x_1 = spline[0, :]
    y_1 = spline[1, :]
    z   = spline[2, :]

    avg_angle = np.arctan2(y_1[-1]-y_1[0], x_1[-1]-x_1[0])
    x = x_1*np.cos(-avg_angle) - y_1*np.sin(-avg_angle)
    y = x_1*np.sin(-avg_angle) + y_1*np.cos(-avg_angle)

    # The depth contribution
    out_phase  = (-np.pi / (lam * z))[None,:] * slm_coords_y**2
    # The y shift component
    out_phase += -(2*np.pi/lam * y/z)[None,:] * slm_coords_y
    # The x component
    out_phase += (2*np.pi/lam * (cumulative_trapezoid((x-slm_coords_1d)/z, slm_coords_1d, initial=0)))[None,:]

    # rotate via campo complesso per evitare artefatti da wrapping
    field_real = rotate(np.cos(out_phase), np.degrees(avg_angle), mode="edge")
    field_imag = rotate(np.sin(out_phase), np.degrees(avg_angle), mode="edge")
    return np.angle(field_real + 1j * field_imag)

def propagate_and_crop(test, z):
    out, coords = propagate(test, z)
    intensity = np.abs(out)**2
    prof      = intensity[res//2, :]
    active_px = np.where(prof > prof.max() * 0.01)[0]
    x0 = max(active_px[0] - 50, 0)
    x1 = min(active_px[-1] + 50, res-1)
    ext = [coords[x0]*1e3, coords[x1]*1e3, coords[x0]*1e3, coords[x1]*1e3]
    return intensity, coords, prof, x0, x1, ext

#%% Tre pupille
gauss_full  = np.exp(-(slm_coords_x**2 + slm_coords_y**2) / gauss_sigma**2)
circ        = slm_coords_x**2 + slm_coords_y**2 < active_radius**2
pupil_names = ['uniforme', 'gaussiana hard cut', 'gaussiana']
pupil_list  = [circ.astype(float), np.where(circ, gauss_full, 0), gauss_full]

#%% Plot 1 — retta orizzontale z costante
fig, axes = plt.subplots(3, 3, figsize=(15, 9))
fig.suptitle('Retta orizzontale — z costante')

for row in range(3):
    pupil_I = pupil_list[row]
    s = make_s(pupil_I)

    spl_x = 1.4 * s * (d*res/2)
    spline = np.stack([spl_x, np.zeros(res), np.ones(res) * 0.7])
    phase  = spline_to_phase(spline, s)

    intensity, coords, prof, x0, x1, ext = propagate_and_crop(pupil_I * np.exp(1j * phase), 0.7)

    axes[row, 0].imshow(pupil_I, extent=[-active_radius*1e3, active_radius*1e3,
                                          -active_radius*1e3, active_radius*1e3], cmap='hot')
    axes[row, 0].set_title(f'{pupil_names[row]} — illuminazione')
    axes[row, 1].imshow(intensity[x0:x1, x0:x1], extent=ext, cmap='hot', origin='lower')
    axes[row, 1].set_title(f'{pupil_names[row]} — intensità 2D')
    axes[row, 2].plot(coords[x0:x1]*1e3, prof[x0:x1])
    axes[row, 2].set_title(f'{pupil_names[row]} — profilo 1D')
    axes[row, 2].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

#%% Plot 2 — retta tiltata in profondità, 3 piani
fig, axes = plt.subplots(3, 4, figsize=(20, 12))
fig.suptitle('Retta tiltata in profondità')

for row in range(3):
    pupil_I = pupil_list[row]
    s = make_s(pupil_I)

    spl_x  = 1.4 * s * (d*res/2)
    spl_z  = 0.5 + 0.4 * (s + 1)
    spline = np.stack([spl_x, np.zeros(res), spl_z])
    phase  = spline_to_phase(spline, s)
    test   = pupil_I * np.exp(1j * phase)

    axes[row, 0].imshow(pupil_I, extent=[-active_radius*1e3, active_radius*1e3,
                                          -active_radius*1e3, active_radius*1e3], cmap='hot')
    axes[row, 0].set_title(f'{pupil_names[row]} — illuminazione')

    for col, z_p in enumerate([spl_z[0], spl_z[res//2], spl_z[-1]]):
        intensity, coords, prof, x0, x1, ext = propagate_and_crop(test, z_p)
        axes[row, col+1].imshow(intensity[x0:x1, x0:x1], extent=ext, cmap='hot', origin='lower')
        axes[row, col+1].set_title(f'{pupil_names[row]} — z={z_p:.3f} m')

plt.tight_layout()
plt.show()

#%% Plot 3 — arco 20°
arco   = 45
raggio = 0.007
raggio = 0.004
# raggio = 0.002

distance = 0.7

fig, axes = plt.subplots(3, 3, figsize=(15, 9))
fig.suptitle(f'Arco {arco}° — raggio {raggio*1e3:.0f} mm')

for row in range(3):
    pupil_I = pupil_list[row]
    s = make_s(pupil_I)

    spl_x  = -raggio + raggio * np.cos(np.linspace(-np.radians(arco/2), np.radians(arco/2), res))
    spl_y  =           raggio * np.sin(np.linspace(-np.radians(arco/2), np.radians(arco/2), res))
    spline = np.stack([spl_x, spl_y, np.ones(res) * distance])
    phase  = spline_to_phase(spline, s)

    out, coords = propagate(pupil_I * np.exp(1j * phase), distance)
    intensity = np.abs(out)**2

    # punti inizio e fine spline in coordinate immagine
    x_start, y_start = spl_x[0],  spl_y[0]
    x_end,   y_end   = spl_x[-1], spl_y[-1]

    # zoom attorno ai due punti estremi
    margin = 0.005  # m
    x_center = (x_start + x_end) / 2
    y_center = (y_start + y_end) / 2
    xlim = [(x_center - margin)*1e3, (x_center + margin)*1e3]
    ylim = [-(y_center + margin)*1e3, -(y_center - margin)*1e3]  # y invertita

    axes[row, 0].imshow(pupil_I, extent=[-active_radius*1e3, active_radius*1e3,
                                          -active_radius*1e3, active_radius*1e3], cmap='hot')
    axes[row, 0].set_title(f'{pupil_names[row]} — illuminazione')

    axes[row, 1].imshow(intensity, extent=[coords[0]*1e3, coords[-1]*1e3,
                                            coords[0]*1e3, coords[-1]*1e3],
                        cmap='hot', origin='lower')
    axes[row, 1].plot(x_start*1e3, -y_start*1e3, 'o', color='white', markersize=8, markeredgewidth=1.5, markerfacecolor='none')
    axes[row, 1].plot(x_end*1e3,   -y_end*1e3,   'o', color='white', markersize=8, markeredgewidth=1.5, markerfacecolor='none')
    # axes[row, 1].plot(spl_x*1e3, -spl_y*1e3, '--', color='white', linewidth=0.8, alpha=0.6)
    axes[row, 1].set_xlim(xlim)
    axes[row, 1].set_ylim(ylim)
    axes[row, 1].set_title(f'{pupil_names[row]} — intensità 2D (zoom)')

    axes[row, 2].imshow(phase % (2*np.pi), cmap='hsv')
    axes[row, 2].set_title(f'{pupil_names[row]} — fase')

plt.tight_layout()
plt.show()
# %%

#%% Plot 5 — profilo 1D lungo la curva, tre illuminazioni
arco     = 45
raggio   = 0.004
distance = 0.7

fig, axes = plt.subplots(3, 2, figsize=(12, 9))
fig.suptitle(f'Profilo lungo la curva — arco {arco}°')

for row in range(3):
    pupil_I = pupil_list[row]
    s = make_s(pupil_I)

    spl_x  = -raggio + raggio * np.cos(np.linspace(-np.radians(arco/2), np.radians(arco/2), res))
    spl_y  =           raggio * np.sin(np.linspace(-np.radians(arco/2), np.radians(arco/2), res))
    spline = np.stack([spl_x, spl_y, np.ones(res) * distance])
    phase  = spline_to_phase(spline, s)

    out, coords = propagate(pupil_I * np.exp(1j * phase), distance)
    intensity   = np.abs(out)**2

    # per ogni punto della spline, trova il pixel più vicino e leggi l'intensità
    scale  = (res - 1) / (coords[-1] - coords[0])
    px     = np.clip(((spl_x - coords[0]) * scale).astype(int), 0, res-1)
    py     = np.clip(((-spl_y - coords[0]) * scale).astype(int), 0, res-1)
    profile_along_curve = intensity[py, px]

    # ascissa: lunghezza d'arco
    arc_length = np.cumsum(np.sqrt(np.diff(spl_x, prepend=spl_x[0])**2 +
                                   np.diff(spl_y, prepend=spl_y[0])**2)) * 1e3  # mm

    axes[row, 0].imshow(intensity, extent=[coords[0]*1e3, coords[-1]*1e3,
                                            coords[0]*1e3, coords[-1]*1e3],
                        cmap='hot', origin='lower')
    axes[row, 0].plot(spl_x*1e3, -spl_y*1e3, '--', color='white', linewidth=0.8, alpha=0.6)
    axes[row, 0].set_title(f'{pupil_names[row]} — intensità 2D')

    axes[row, 1].plot(arc_length, profile_along_curve)
    axes[row, 1].set_title(f'{pupil_names[row]} — profilo lungo la curva')
    axes[row, 1].set_xlabel('lunghezza d\'arco [mm]')
    axes[row, 1].set_ylabel('intensità')
    axes[row, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
# %%
#%% Plot 6 — zero padding 2x
arco     = 45
raggio   = 0.01
raggio   = 0.04
distance = 0.7

res_pad  = res * 2

fig, axes = plt.subplots(3, 2, figsize=(12, 9))
fig.suptitle(f'Profilo lungo la curva — zero padding 2x — arco {arco}°')

for row in range(3):
    pupil_I = pupil_list[row]
    s = make_s(pupil_I)

    spl_x  = -raggio + raggio * np.cos(np.linspace(-np.radians(arco/2), np.radians(arco/2), res))
    spl_y  =           raggio * np.sin(np.linspace(-np.radians(arco/2), np.radians(arco/2), res))
    spline = np.stack([spl_x, spl_y, np.ones(res) * distance])
    phase  = spline_to_phase(spline, s)

    # zero padding: inserisci il campo al centro di un array 2x
    field     = pupil_I * np.exp(1j * phase)
    field_pad = np.zeros((res_pad, res_pad), dtype=complex)
    offset    = res // 2
    field_pad[offset:offset+res, offset:offset+res] = field

    # propaga il campo paddato
    freqs_pad  = fftshift(fftfreq(res_pad, d))
    coords_pad = lam * distance * freqs_pad
    field_curved = field_pad * np.exp(1j * (np.pi / (lam * distance)) *
                   (np.meshgrid(freqs_pad*lam*distance, freqs_pad*lam*distance)[0]**2 +
                    np.meshgrid(freqs_pad*lam*distance, freqs_pad*lam*distance)[1]**2) * 0)
    # propagazione Fresnel sul campo paddato
    slm_pad_x, slm_pad_y = np.meshgrid(d*(np.arange(res_pad)-res_pad/2),
                                         d*(np.arange(res_pad)-res_pad/2))
    field_curved = field_pad * np.exp(1j * (np.pi / (lam * distance)) * (slm_pad_x**2 + slm_pad_y**2))
    out_pad      = fftshift(fft2(fftshift(field_curved))) / (lam * distance)
    intensity    = np.abs(out_pad)**2

    # per ogni punto della spline, trova il pixel più vicino
    scale = (res_pad - 1) / (coords_pad[-1] - coords_pad[0])
    px    = np.clip(((spl_x - coords_pad[0]) * scale).astype(int), 0, res_pad-1)
    py    = np.clip(((-spl_y - coords_pad[0]) * scale).astype(int), 0, res_pad-1)
    profile_along_curve = intensity[py, px]

    arc_length = np.cumsum(np.sqrt(np.diff(spl_x, prepend=spl_x[0])**2 +
                                   np.diff(spl_y, prepend=spl_y[0])**2)) * 1e3

    axes[row, 0].imshow(intensity, extent=[coords_pad[0]*1e3, coords_pad[-1]*1e3,
                                            coords_pad[0]*1e3, coords_pad[-1]*1e3],
                        cmap='hot', origin='lower')
    axes[row, 0].plot(spl_x*1e3, -spl_y*1e3, '--', color='white', linewidth=0.8, alpha=0.6)
    axes[row, 0].set_title(f'{pupil_names[row]} — intensità 2D (pad 2x)')

    axes[row, 1].plot(arc_length, profile_along_curve)
    axes[row, 1].set_title(f'{pupil_names[row]} — profilo lungo la curva (pad 2x)')
    axes[row, 1].set_xlabel('lunghezza d\'arco [mm]')
    axes[row, 1].set_ylabel('intensità')
    axes[row, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
# %%
