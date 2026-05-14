"""
Golub/Dresel focusator — focalizzazione di un beam gaussiano su una linea retta uniforme
=========================================================================================
Riferimenti:
  [G91] Golub, Sisakyan, Soifer — "Infra-red Radiation Focusators", Opt. Lasers Eng. 15 (1991)
  [D96] Dresel, Beyerlein, Schwider — "Design and fabrication of CGH beam-shaping holograms",
        Appl. Opt. 35 (1996)

Idea fisica (ray-tracing approach)
-----------------------------------
Si cerca una funzione di fase phi(u,v) sull'SLM tale che ogni raggio che parte da u
arrivi a un punto x(u) nel piano focale. Il mapping x(u) è scelto in modo che
l'energia redistribuita sia uniforme sulla linea focale.

Il problema si riduce a tre passi:
  1. Trovare il mapping x(u) che conserva l'energia  [G91 eq.5, D96 eq.4-5]
  2. Ricavare la fase integrando l'equazione dell'eikonal  [G91 eq.3, D96 eq.2]
  3. Fattorizzare la fase 2D in componente x (redistribuzione) + y (lente cilindrica)  [G91 eq.20]
"""

#%%
import numpy as np
import matplotlib.pyplot as plt
from numpy.fft import fft2, fftshift, fftfreq
from scipy.special import erf

#%% System parameters
res = 1080
d = 8 * 1e-6        # pixel size [m]
lam = 532 * 1e-9    # wavelength [m]
gauss_sigma = 1.5 * 1e-3   # waist del campo gaussiano [m]
active_radius = d * res / 2

#%% Coordinate SLM
slm_coords_1d = d * (np.arange(res) - res / 2)
slm_coords_x, slm_coords_y = np.meshgrid(slm_coords_1d, slm_coords_1d)

# Beam incidente: gaussiana circolare, nessun taglio di apertura.
# pupil_I è l'AMPIEZZA del campo, non l'intensità.
# L'intensità è pupil_I**2 = exp(-2r^2/sigma^2).
pupil_I = np.exp(-(slm_coords_x**2 + slm_coords_y**2) / gauss_sigma**2)

#%% Functions
def propagate(field, z):
    freqs = fftshift(fftfreq(res, d))
    coords_1d = lam * z * freqs
    field_curved = field * np.exp(1j * (np.pi / (lam * z)) * (slm_coords_x**2 + slm_coords_y**2))
    return fftshift(fft2(fftshift(field_curved))) / (lam * z), coords_1d

def golub_phase_2d(u, v, sigma, x0, A, f):
    """
    Calcola la fase CGH per focalizzare un beam gaussiano su una linea orizzontale uniforme.

    Parametri
    ---------
    u, v   : griglie 2D delle coordinate SLM [m]
    sigma  : waist del campo gaussiano [m]  (NB: intensità = exp(-2r^2/sigma^2))
    x0     : semi-lunghezza della linea focale [m]
    A      : semi-apertura dell'SLM [m]
    f      : distanza focale [m]

    Passo 1 — Mapping x(u)  [G91 eq.17]
    ------------------------------------
    La conservazione dell'energia richiede che la CDF dell'intensità incidente
    sia uguale alla CDF della distribuzione uniforme sulla linea:

        integral_{-A}^{u} I_marginal(u') du'   =   (x(u) + x0) / (2*x0)

    Per una gaussiana circolare, la proiezione dell'intensità su u (integrata in v) è:
        I_marginal(u) = exp(-2u^2/sigma^2) * costante

    La cui CDF è proporzionale a erf(u * sqrt(2) / sigma) = erf(u / c)
    con  c = sigma / sqrt(2).

    Il mapping risultante è:
        x(u) = x0 * erf(u/c) / erf(A/c)                          [G91 eq.17]

    Passo 2 — Fase 1D  [G91 eq.18]
    --------------------------------
    L'equazione dell'eikonal in approssimazione parassiale è:
        d phi / du = k * (x(u) - u) / f                           [G91 eq.3]

    Integrando analiticamente, usando il fatto che la primitiva di erf(u/c) è
        u * erf(u/c) + c/sqrt(pi) * exp(-(u/c)^2)

    si ottiene:
        phi_x(u) = k/f * [ x0/erf(A/c) * (u*erf(u/c) + c/sqrt(pi)*exp(-(u/c)^2))
                           - u^2/2 ]

    Passo 3 — Fattorizzazione 2D  [G91 eq.20]
    ------------------------------------------
    Per una linea parallela all'asse x, il problema è separabile:
        phi(u,v) = phi_x(u) + phi_y(v)

    dove phi_y(v) = -k*v^2/(2f) è semplicemente una lente cilindrica che
    focalizza tutta l'energia in y=0 nel piano focale. Non ridistribuisce
    nulla in y, porta solo ogni raggio a convergere sulla linea.
    """
    k = 2 * np.pi / lam

    # c è il parametro dell'erf nel mapping — deriva dalla CDF della
    # proiezione 2D->1D dell'intensità gaussiana (vedi Passo 1)
    c = sigma / np.sqrt(2)

    # normalizzazione: erf(A/c) tiene conto del fatto che l'apertura è finita
    # (se A >> c, erf(A/c) -> 1 e il beam è praticamente tutto dentro l'apertura)
    norm = erf(A / c)

    # primitiva analitica di erf(t/c):  integral erf(t/c) dt = t*erf(t/c) + c/sqrt(pi)*exp(-(t/c)^2)
    antideriv = lambda t: t * erf(t / c) + c / np.sqrt(np.pi) * np.exp(-(t / c)**2)

    # fase 1D lungo u: redistribuisce l'energia dalla gaussiana alla linea uniforme
    phi_x = k / f * (x0 / norm * antideriv(u) - u**2 / 2)

    # fase 1D lungo v: lente cilindrica pura, focalizza in y=0
    phi_y = -k * v**2 / (2 * f)

    return phi_x + phi_y

#%% Parameters
f_focal = 0.7                    # distanza focale [m]
x0_line = 1.0 * active_radius   # semi-lunghezza della linea focale [m]

#%% Phase and field
phase = golub_phase_2d(slm_coords_x, slm_coords_y,
                       sigma=gauss_sigma, x0=x0_line, A=active_radius, f=f_focal)
field = pupil_I * np.exp(1j * phase)

#%% Fase e ampiezza
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].imshow(pupil_I, cmap='gray')
axes[0].set_title('Ampiezza (pupil gaussiana)')
axes[1].imshow(phase % (2 * np.pi), cmap='hsv')
axes[1].set_title('Fase Golub')
plt.tight_layout()
plt.show()

#%% Intensità a fuoco
out, coords = propagate(field, f_focal)
intensity = np.abs(out)**2

plt.figure(figsize=(8, 5))
plt.imshow(intensity / intensity.max(), cmap='hot', origin='lower',
           extent=[coords[0]*1e3, coords[-1]*1e3]*2)
plt.colorbar(label='I norm.')
plt.title(f'Piano focale — z={f_focal*1e3:.0f} mm')
plt.xlabel('x [mm]'); plt.ylabel('y [mm]')
plt.xlim(-x0_line*1e3*2, x0_line*1e3*2)
plt.ylim(-x0_line*1e3*0.5, x0_line*1e3*0.5)
plt.show()

#%% Profilo 1D a fuoco
prof = intensity[res//2, :]
plt.figure(figsize=(7, 3))
plt.plot(coords*1e3, prof / prof.max())
plt.axvline(-x0_line*1e3, color='r', lw=0.8, ls='--', label='bordi attesi')
plt.axvline( x0_line*1e3, color='r', lw=0.8, ls='--')
plt.xlim(-x0_line*1e3*2, x0_line*1e3*2)
plt.xlabel('x [mm]'); plt.ylabel('I norm.')
plt.title('Profilo a fuoco — slice y=0')
plt.legend(); plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

#%% Equivalenza mapping analitico Golub vs CDF numerica (make_s)
# Il make_s del codice originale calcola esattamente la stessa CDF:
#   s(u) = -1 + cumsum( sum(pupil_I**2, axis=0) / sum(pupil_I**2) * 2 )
# che è la CDF discreta della proiezione dell'intensità su u,
# normalizzata in [-1, 1]. Il mapping x(u) = x0 * s(u) coincide con
# x0 * erf(u/c) / erf(A/c) quando la pupilla è gaussiana pura.

s_numerico = -1 + np.cumsum(np.sum(pupil_I**2, axis=0) / np.sum(pupil_I**2) * 2)
x_numerico = x0_line * s_numerico
x_golub    = x0_line * erf(slm_coords_1d / (gauss_sigma/np.sqrt(2))) / erf(active_radius / (gauss_sigma/np.sqrt(2)))

plt.figure(figsize=(7, 3))
plt.plot(slm_coords_1d*1e3, x_numerico*1e3, lw=2,      label='CDF numerica (make_s)')
plt.plot(slm_coords_1d*1e3, x_golub*1e3,    '--', lw=2, label='Golub analitico erf')
plt.xlabel('u [mm]'); plt.ylabel('x(u) [mm]')
plt.title('Equivalenza mapping: CDF numerica vs erf Golub')
plt.legend(); plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()