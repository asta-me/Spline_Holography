import numpy as np
import matplotlib.pyplot as plt
from numpy.fft import fft2, ifft2, fftshift, ifftshift, fftfreq
from scipy.ndimage import maximum_filter

#%% 1. Parametri di Sistema
res = 1080
d = 8 * 1e-6
lam = 532 * 1e-9
gauss_sigma = 1.5 * 1e-3
f_focal = 0.1
k = 2 * np.pi / lam

# Coordinate SLM
slm_coords_1d = d * (np.arange(res) - res / 2)
slm_coords_x, slm_coords_y = np.meshgrid(slm_coords_1d, slm_coords_1d)
slm_r = np.sqrt(slm_coords_x**2 + slm_coords_y**2)
slm_theta = np.arctan2(slm_coords_y, slm_coords_x) # Da -pi a pi

pupil_I = np.exp(-(slm_r**2) / gauss_sigma**2)

# Coordinate Piano Focale
freqs = fftshift(fftfreq(res, d))
focal_coords = lam * f_focal * freqs

#%% 2. Generazione della Spline Target (Sinusoide)
N_segments = 150  # In quanti pezzetti dividiamo la curva (e l'SLM)

# Generiamo la traccia ideale (es. un'onda sinusoidale di 6 mm di larghezza)
x_spline = np.linspace(-0.003, 0.003, N_segments)
y_spline = 0.0015 * np.sin(2 * np.pi * x_spline / 0.004)

#%% 3. Inizializzazione: Il "Geometric Seed" (Trasporto Ottimo Cartesiano)
print("Costruzione del Seed Geometrico (Mappatura Colonne -> Punti)...")
seed_phase = np.zeros((res, res))

# Invece degli angoli polari, dividiamo l'asse X dell'SLM in N_segments strisce verticali
x_bins = np.linspace(slm_coords_1d[0], slm_coords_1d[-1], N_segments + 1)

for i in range(N_segments):
    # Ritagliamo una fetta verticale dell'SLM
    mask = (slm_coords_x >= x_bins[i]) & (slm_coords_x < x_bins[i+1])
    
    # Creiamo il prisma per deviare SOLO QUESTA FETTA verso il punto corrispondente (x_spline, y_spline)
    phase_prism = (k / f_focal) * (x_spline[i] * slm_coords_x + y_spline[i] * slm_coords_y)
    
    # Assegniamo la fase alla fetta
    seed_phase[mask] = phase_prism[mask]

# Verifichiamo cosa produce il seed puro (prima del GS)
E_seed_focal = fftshift(fft2(fftshift(pupil_I * np.exp(1j * seed_phase))))
I_seed = np.abs(E_seed_focal)**2
#%% 4. Preparazione Maschera Bersaglio Analitica e Continua per GS
print("Preparazione Maschera Bersaglio Continua...")

# Creiamo una griglia 2D delle coordinate focali reali
focal_coords_x, focal_coords_y = np.meshgrid(focal_coords, focal_coords)

# Calcoliamo il valore analitico della curva y = f(x) per l'intera griglia orizzontale
y_analytical = 0.0015 * np.sin(2 * np.pi * focal_coords_x / 0.004)

# Creiamo una maschera per limitare la sinusoide solo nel range x che ci interessa (da -3mm a +3mm)
x_mask = (focal_coords_x >= -0.003) & (focal_coords_x <= 0.003)

# Invece di pixel binari 0/1 discreti, disegniamo un profilo trasversale Gaussiano liscio.
# Assegna 1.0 esattamente sulla curva, e sfuma morbidamente a 0 man mano che ci si allontana.
line_thickness = 0.0001  # Spessore della linea (es. 150 micron)
target_amp = np.exp(-((focal_coords_y - y_analytical)**2) / (line_thickness**2))

# Tagliamo via le code orizzontali fuori dal range
target_amp = target_amp * x_mask

#%% 5. Algoritmo Iterativo (Gerchberg-Saxton)
print("Avvio GS con Geometric Seed...")
N_iter = 30

# Partiamo dal nostro seed perfetto invece che da rumore casuale!
E_slm = pupil_I * np.exp(1j * seed_phase)

for i in range(N_iter):
    # Forward al piano focale
    E_focal = fftshift(fft2(fftshift(E_slm)))
    
    # Imponiamo il vincolo di Ampiezza (forziamo l'energia dentro la maschera)
    # Manteniamo la fase calcolata dall'FFT
    E_focal = target_amp * np.exp(1j * np.angle(E_focal))
    
    # Backward al piano dell'SLM
    E_slm_new = ifftshift(ifft2(ifftshift(E_focal)))
    
    # Imponiamo il vincolo dell'SLM (Illuminazione Gaussiana, manteniamo la fase nuova)
    E_slm = pupil_I * np.exp(1j * np.angle(E_slm_new))

final_phase = np.angle(E_slm)
I_final = np.abs(fftshift(fft2(fftshift(pupil_I * np.exp(1j * final_phase)))))**2

#%% 6. Visualizzazione Comparativa
ext = [focal_coords[0]*1e3, focal_coords[-1]*1e3, focal_coords[0]*1e3, focal_coords[-1]*1e3]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Optimal Transport Seed + Gerchberg-Saxton su Spline', fontsize=16)

# Seed
axes[0, 0].imshow(seed_phase % (2*np.pi), cmap='hsv')
axes[0, 0].set_title('1. Fase Seed (Spicchi di Prismi)')
axes[0, 0].axis('off')

# Intensità del Seed (Prima del GS)
axes[0, 1].imshow(I_seed, cmap='hot', origin='lower', extent=ext, vmax=0.05*I_seed.max())
axes[0, 1].set_title('2. Intensità Seed (Geometria Pura)')
axes[0, 1].set_xlim(-5, 5); axes[0, 1].set_ylim(-5, 5)

# Fase Finale (Dopo GS)
axes[1, 0].imshow(final_phase % (2*np.pi), cmap='hsv')
axes[1, 0].set_title(f'3. Fase post-GS ({N_iter} Iterazioni)')
axes[1, 0].axis('off')

# Intensità Finale
axes[1, 1].imshow(I_final, cmap='hot', origin='lower', extent=ext)
axes[1, 1].plot(x_spline*1e3, y_spline*1e3, 'w--', lw=1, alpha=0.5, label='Spline Target')
axes[1, 1].set_title('4. Intensità Finale Liscissima')
axes[1, 1].set_xlim(-5, 5); axes[1, 1].set_ylim(-5, 5)
axes[1, 1].legend()

plt.tight_layout()
plt.show()