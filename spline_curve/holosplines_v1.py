"""
Ciao Marco,

trovi in questo illegalissimo file zip il mio codice allo stato attuale per le splines. separatamente, via whatsapp, ti mando I conti sulla fase lungo x, che però non sembra essere problematica, I problemi insorgono quando la y della spline non è costante.

Buona serata,

Paolo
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
    # The depth contribution, for each vertical slice add a quadratic component proportional to z
    phase=-(slm_coords_y**2)*(np.pi / (lam * z[None,:]))
    # The y shift component, linear contribution in z at each vertical slice
    phase+=-y[None,:]/z[None,:]*slm_coords_y*2*np.pi/lam
    # The x component, equal to the primitive of (x-x_slm)/z
    phase+=2*np.pi/lam*(cumulative_trapezoid((x[None,:]-slm_coords_x)/z[None,:],slm_coords_1d,initial=0,axis=1))

    return phase

# Defining an arbitrary spline, change spl_y and spl_z to highlight the problem. The problem does not appear
# if spl_y is constant at 0 the problem does not appear
spl_x=s*1.2*slm_coords_1d[int(3*res/4)]+0.001
# spl_y=0.1*spl_x#+30.0*spl_x**2
spl_y=np.zeros_like(spl_x)
# spl_z=np.ones(res)*0.2
spl_z=np.ones(res)*0.2+1000*spl_x**2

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
plt.plot(spl_y[np.where(np.abs(s)<1)],spl_z[np.where(np.abs(s)<1)],linestyle='dotted',color='r')
plt.show()