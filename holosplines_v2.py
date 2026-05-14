"""
Ciao Marco,

ti mando la versione aggiornata del codice: ho risolto il problema sulle z, ora sembra funzionare per bene. La soluzione al problema sta nel fatto che la curvatura lungo y che determina la posizione del fuoco in z va riscalata in base all'angolo locale fra direzione della spline e asse x. Giuro che facendo un disegnetto ha senso, ma formalizzarlo bene sarà un altro discorso. Quando hai tempo, senza fretta, proveresti a proiettare una linea curva con un slm e vedere se esce bene quanto nella simulazione?
Se funziona il lavoro da farci sopra sarebbe ancora piuttosto vasto, potremmo assegnarlo almeno in parte al tesista computer scientist. Ti scrivo qui una to-do list per non dimenticarmene:

- Il codice va (molto) ottimizzato. Al momento tutti i conti sono fatti anche sui pixel non utilizzati della pupilla, oltre al fatto che, visto che l'angolo fra asse x e spline deve rimanere piccolo, le funzioni coseno e arcotangente andrebbero sostituite con la loro espansione in Taylor al primo ordine, in modo da mantenere tutto in forma di polinomio. Penso sia possibile condensare tutto in una riga sola con un singolo uso di "[None, :]", che per quanto sia una feature super utile di Python è anche molto computazionalmente intensiva.
- Dovremmo poter dare in input una spline più lunga e non quasi-parallela all'asse x, e poterla segmentare in fretta in sotto sezioni quasi-dritte nel piano x-y, poi calcolare l'ologramma di ogni sotto-spline applicando l'opportuna matrice di rotazione, per poi fare WGS per ricombinarle, con intensità inversamente proporzionali alla lunghezza.
- Una volta fatto ciò, dovremmo vedere se esiste un formato "standard" per oggetti 3d rappresentati come gruppi di spline, o trovare un modo di convertire immagini o modelli poligonali in gruppi di spline. Nella mia mente dovrebbe essere quantomeno fattibile creare una libreria di lettere e numeri, ognuno formato da al massimo una decina di sotto-spline, ma forse sono troppo ottimista.
- Temo che per pubblicare il metodo ci toccherà in qualche modo implementare il metodo di Blinder e fare una comparazione, o quantomeno dimostrare sperimentalmente che il suo metodo non funziona per spline più grandi della superficie dell'SLM.

Scusa la mia follia improvvisa, se non si capisce nulla di questa mail o del codice ne parliamo con calma quando c'è tempo (dovrei passare in SEL venerdì).
"""


import numpy as np
import matplotlib.pyplot as plt
from numpy.fft import fft2, fftshift, fftfreq
from skimage.transform import resize
from scipy.integrate import cumulative_trapezoid


# System parameters
res = 1024 #resolution of the simulation
d = 10 * 1e-6 #pixel size
lam = 633 * 1e-9 #wavelength
gauss_sigma = 3 * 1e-3 #Beam waist of the illumination
active_radius = 2.56 * 1e-3 #radius of pupil hard cut


# Coordinates of each pixel at the SLM plane, in 1D and 2D
slm_coords_1d = np.linspace(-1, 1, res) * res * d * 0.5
slm_coords_x, slm_coords_y = np.meshgrid(slm_coords_1d, slm_coords_1d)

# List of pixels within the pupil aperture
active_area=np.where(slm_coords_x ** 2 + slm_coords_y ** 2<active_radius**2)

# Array with the light intensity at the SLM
pupil_I=np.zeros((res,res))
pupil_I[active_area] = np.exp(-(slm_coords_x ** 2 + slm_coords_y ** 2)/gauss_sigma**2)[active_area]

# Linear coordinate along the spline, the uncommented line compensate for non-uniform illumination,
# switching to the uncommented one doesn't correct.
# In both cases s goes from -1 to 1 within the hard edge aperture
s=-1+np.cumsum(np.sum(pupil_I**2,axis=0)/np.sum(pupil_I**2)*2)
# s=slm_coords_1d/active_radius



# Code "adapted" (read: stolen) from Marco's lecture on Fresnel propagation
#-----------------------------------------------------------------------------------------------------------
freqs = fftshift(fftfreq(res, d))

def propagate(field,z):
    coords_1d = lam * z * freqs
    field_curved = field * np.exp(1j * (np.pi / (lam * z)) * (slm_coords_x ** 2 + slm_coords_y ** 2))
    return fftshift(fft2(fftshift(field_curved)))/(lam * z), coords_1d

#-----------------------------------------------------------------------------------------------------------

# The actually useful function, x,y and z must be 1D arrays with the same shape of s
def coords_to_phase(x,y,z):
    # The depth contribution, for each vertical slice add a quadratic component inversely proportional to z
    # I need to rescale the actual y step with the cosine of the local angle between the spline and the x axis
    angle = np.arctan2(np.gradient(y),np.gradient(s*slm_coords_1d[np.argmin(np.abs(slm_coords_1d-active_radius))]))
    out_phase=(-np.pi / (lam * z))[None,:]*(slm_coords_y*np.cos(angle))**2
    # # The y shift component, linear contribution proportional to y/z at each vertical slice
    out_phase+=-(2*np.pi/lam*y/z)[None,:]*slm_coords_y
    # The x component, proportional to the primitive of (x-x_slm)/z
    out_phase+=(2*np.pi/lam*(cumulative_trapezoid((x-slm_coords_1d)/z,slm_coords_1d,initial=0)))[None,:]

    return out_phase

# Defining an arbitrary spline, making sure the angle on the x-y plane stays small
spl_x=0.001+1.2*s*slm_coords_1d[np.argmin(np.abs(slm_coords_1d-active_radius))]
spl_y=0.0005+0.05*spl_x+15*spl_x**2
spl_z=np.ones(res)*0.2+0.6*spl_x+1000*spl_x**2

# Calculate and show the phase, with a red line highlighting the intensity hard cut
phase=coords_to_phase(spl_x,spl_y,spl_z)
plt.imshow(phase%np.pi, extent=[-d*res/2,d*res/2,-d*res/2,d*res/2])
plt.plot(active_radius*np.cos(np.linspace(0,2*np.pi,1000)),active_radius*np.sin(np.linspace(0,2*np.pi,1000)), color='r')
plt.show()

# The field at the SLM
test=pupil_I*np.exp(1j*phase)

#Prepare an empty array of 100 images for 3d simulation
stack=np.zeros((100,res,res))

# Propagate in Fresnel, keep the x-y size constant at the one of the first plane
for i,z in enumerate(np.linspace(0.15,0.25,100)):
    print(z)
    out=propagate(test,z)

    # at the first plane of propagation, we save the entire array, and save in x_min and x_max the coordinates of the
    #edge pixels
    if i==0:
        x_min,x_max=out[1][0], out[1][-1]
        stack[i] = np.abs(out[0]) ** 2

    # at all other planes, we crop the output at the pixels closer to the edges of the first plane
    else:
        start=np.argmin((out[1]-x_min)**2)
        stop=np.argmin((out[1]-x_max)**2)
        stack[i] = resize((np.abs(out[0]) ** 2)[start:stop,start:stop],(res,res))


# Show the 3 maximum intensity projection of the array, along the three axes
plt.imshow(np.amax(stack,axis=0),extent=[x_min,x_max,x_min,x_max])
plt.plot(spl_x[np.where(np.abs(s)<1)],spl_y[np.where(np.abs(s)<1)],linestyle='dotted',color='r')
plt.show()
plt.imshow(np.amax(stack,axis=1),extent=[x_min,x_max,0.25,0.15])
plt.plot(spl_x[np.where(np.abs(s)<1)],spl_z[np.where(np.abs(s)<1)],linestyle='dotted',color='r')
plt.show()
plt.imshow(np.amax(stack,axis=2),extent=[x_min,x_max,0.25,0.15])
plt.plot(-spl_y[np.where(np.abs(s)<1)],spl_z[np.where(np.abs(s)<1)],linestyle='dotted',color='r')
plt.show()