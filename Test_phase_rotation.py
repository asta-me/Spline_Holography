import numpy as np
import matplotlib.pyplot as plt
from skimage.transform import rotate

res = 512
x = np.linspace(-1, 1, res)
X, Y = np.meshgrid(x, x)

# pupilla circolare gaussiana
gauss_sigma = 0.3
pupil = np.exp(-(X**2 + Y**2) / gauss_sigma**2)
pupil[X**2 + Y**2 > 0.8**2] = 0

# fase semplice con molti cicli
phase = (20 * X) % (2*np.pi) - np.pi

angle_deg = 30

# metodo 1: ruota la fase direttamente
phase_direct = rotate(phase, angle_deg, mode="edge")

# metodo 2: ruota campo complesso
field_real    = rotate(np.cos(phase), angle_deg, mode="edge")
field_imag    = rotate(np.sin(phase), angle_deg, mode="edge")
phase_complex = np.angle(field_real + 1j * field_imag)

def fft_intensity(phase, pupil):
    field = pupil * np.exp(1j * phase)
    return np.abs(np.fft.fftshift(np.fft.fft2(field)))**2

int_direct  = fft_intensity(phase_direct,  pupil)
int_complex = fft_intensity(phase_complex, pupil)

fig, axes = plt.subplots(3, 3, figsize=(15, 12))

def imshow_cb(ax, data, title, cmap='hot', **kwargs):
    im = ax.imshow(data, cmap=cmap, **kwargs)
    plt.colorbar(im, ax=ax)
    ax.set_title(title)

# riga 0: fasi
imshow_cb(axes[0, 0], phase,         'fase originale',          cmap='hsv', vmin=-np.pi, vmax=np.pi)
imshow_cb(axes[0, 1], phase_direct,  'fase — rotazione diretta',  cmap='hsv', vmin=-np.pi, vmax=np.pi)
imshow_cb(axes[0, 2], phase_complex, 'fase — rotazione complesso', cmap='hsv', vmin=-np.pi, vmax=np.pi)

# riga 1: intensità che viene propagata (pupilla * exp(i*fase))
imshow_cb(axes[1, 0], pupil,                            'pupilla',                    cmap='hot')
# imshow_cb(axes[1, 1], pupil * np.cos(phase_direct),     'Re(campo) — diretto',        cmap='RdBu')
# imshow_cb(axes[1, 2], pupil * np.cos(phase_complex),    'Re(campo) — complesso',      cmap='RdBu')

# riga 2: FFT
imshow_cb(axes[2, 0], np.abs(phase_direct - phase_complex), 'differenza fase |d - c|', cmap='hot')
imshow_cb(axes[2, 1], np.log1p(int_direct),  'FFT — rotazione diretta',   cmap='hot')
imshow_cb(axes[2, 2], np.log1p(int_complex), 'FFT — rotazione complesso',  cmap='hot')

plt.tight_layout()
plt.show()

print(f"Differenza RMS: {np.std(phase_direct - phase_complex):.4f} rad")
print(f"Differenza max: {np.abs(phase_direct - phase_complex).max():.4f} rad")