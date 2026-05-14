"""
Holosplines v3, verisone commentata

Mail di paolo:
 Hola,
versione n-esima e pseudo-finale del codice, fa spline generiche segmentandole in parti di curvatura limitata. 
Al momento la spirale cala in intensità allargandosi per un problema di spaziatura fra I samples della spline di input, non delle funzioni scritte da me. 
I primi segmenti hanno anche il problema di essere più corti del diametro dell'area attiva dell'SLM, quindi formano comunque il secondo fuoco di direzione opposta.
Giocaci pure, fammi sapere se riuscite a proiettare qualcosa di bello con un SLM non simulato
Ciao
Paolo

"""
#%%
import numpy as np
import matplotlib.pyplot as plt
# plt.gca().set_aspect('equal')
from numpy.fft import fft2, fftshift, fftfreq
from skimage.transform import resize, rotate
from scipy.integrate import cumulative_trapezoid
import tifffile

#%% System parameters
res = 1080 # Resolution of the simulation
d = 8 * 1e-6 #Pixel size
lam = 532 * 1e-9 #wavelength
gauss_sigma = 3 * 1e-3 #Beam waist of the illumination
# gauss_sigma = 1.5 * 1e-3 #Beam waist of the illumination
# active_radius = 2.56 * 1e-3 #radius of pupil hard cut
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

#%% Code "adapted" (read: stolen) from Marco's lecture on Fresnel propagation
freqs = fftshift(fftfreq(res, d))
def propagate(field,z):
    coords_1d = lam * z * freqs
    field_curved = field * np.exp(1j * (np.pi / (lam * z)) * (slm_coords_x ** 2 + slm_coords_y ** 2))
    return fftshift(fft2(fftshift(field_curved)))/(lam * z), coords_1d

# Function that segments a long spline in a sequence of spline segments with limited curvature and using
# the parametric variable s defined before.
def spline_segmentation(x,y,z,cos_thresh):
    #Convert the spline in a single array instead of three
    vector_spline=np.stack([x,y,z])
    #Compute the x-y versor arrays in each point of the spline, as the array of the derivatives of the x(S) and y(S)
    #functions.
    direction_vectors=np.gradient(vector_spline[:2],axis=1)
    direction_vectors=direction_vectors/np.sqrt(np.sum(direction_vectors**2,axis=0))

    # Create two empty lists to store the splines and their intensities
    out_splines=[]
    out_ints=[]

    # compute the dot product of all direction vectors with the first direction vector, this is equal to the cosines of
    # the angles between the direction at the beginning of the spline and at each other point
    cosines=np.abs(np.dot(direction_vectors[:,0],direction_vectors))

    # segmentation loop, it stops when all remaining points have angles with each other with cosine higher than
    # the threshold
    while np.amin(cosines)<cos_thresh:
        # break the segment at the first point with cosine under the threshold
        break_index=np.where(cosines<cos_thresh)[0][0]

        # remap the values of the parameter s along the segment so that they follow the spacing of the s parameter
        # determined at the beginning of the code based on the pupil illumination parameters
        old_s=np.arange(0,break_index,1)
        new_s=s*break_index/2+break_index/2

        # interpolate the equally spaced points ot the new s parameters
        out_spline=np.zeros((3,res))
        out_spline[0] = np.interp(new_s, old_s, vector_spline[0, :break_index])
        out_spline[1] = np.interp(new_s, old_s, vector_spline[1, :break_index])
        out_spline[2] = np.interp(new_s, old_s, vector_spline[2, :break_index])

        # store the spline and its intensity, which we set equal to the length along the equally spaced coordinates.
        out_splines.append(out_spline)
        out_ints.append(break_index)

        # remove the spline segment we created from the long spline, and recompute the angles and cosines based on
        # the direction at the beginning of the rest of the line
        vector_spline=vector_spline[:,break_index:]
        direction_vectors=direction_vectors[:,break_index:]
        cosines = np.abs(np.dot(direction_vectors[:, 0], direction_vectors))

    # do the loop operation one last time, with all remaining values along the spline
    break_index=vector_spline.shape[1]
    old_s = np.arange(0, break_index, 1)
    new_s = s * break_index / 2 + break_index / 2

    out_spline = np.zeros((3, res))
    out_spline[0] = np.interp(new_s, old_s, vector_spline[0, :break_index])
    out_spline[1] = np.interp(new_s, old_s, vector_spline[1, :break_index])
    out_spline[2] = np.interp(new_s, old_s, vector_spline[2, :break_index])

    # store the spline and its intensity, which we set equal to the length along the equally spaced coordinates.
    out_splines.append(out_spline)
    out_ints.append(break_index)

    return out_splines,out_ints

# Function computing the phase of a single spline segment
def spline_to_phase(spline):
    # Split the spline back in three separate arrays (have i already mentioned this is bad code?)
    x_1 = spline[0, :]
    y_1 = spline[1, :]
    z = spline[2, :]
    # compute the average angle in the x-y plane along the curve, and rotate the coordinates so that the spline is as
    #horizontal as possible

    avg_angle = np.arctan2(y_1[-1]-y_1[0],x_1[-1]-x_1[0])
    x=x_1*np.cos(-avg_angle)-y_1*np.sin(-avg_angle)
    y=x_1*np.sin(-avg_angle)+y_1*np.cos(-avg_angle)

    plt.plot(x_1,y_1)
    plt.plot(x,y)
    plt.show()

    # The depth contribution, for each vertical slice add a quadratic component inversely proportional to z
    # I need to rescale the actual y step with the cosine of the local angle between the spline and the x axis
    angle = np.arctan2(np.gradient(y),np.gradient(s*slm_coords_1d[np.argmin(np.abs(slm_coords_1d-active_radius))]))
    out_phase=(-np.pi / (lam * z))[None,:]*(slm_coords_y*np.cos(angle))**2
    # # The y shift component, linear contribution proportional to y/z at each vertical slice
    out_phase+=-(2*np.pi/lam*y/z)[None,:]*slm_coords_y
    # The x component, proportional to the primitive of (x-x_slm)/z
    out_phase+=(2*np.pi/lam*(cumulative_trapezoid((x-slm_coords_1d)/z,slm_coords_1d,initial=0)))[None,:]

    # rotate the phase pattern, and therefore the spline segment, back to the intended position
    out_phase=rotate(out_phase, np.degrees(avg_angle), mode="edge")

    return out_phase

# Old code for a single spline segment

# Defining an arbitrary spline, making sure the angle on the x-y plane stays small
# spl_x=0.001+1.4*s*slm_coords_1d[np.argmin(np.abs(slm_coords_1d-active_radius))]
# spl_y=0.0005+0.05*spl_x-15*spl_x**2
# spl_z=np.ones(res)*0.2+1.3*spl_x+1000*spl_x**2
#
# spline=np.stack([spl_x,spl_y,spl_z])
#
# phase = spline_to_phase(spline)
# test=pupil_I*np.exp(1j*phase)
#
# # Calculate and show the phase, with a red line highlighting the intensity hard cut
# phase=coords_to_phase(spl_x,spl_y,spl_z)
# plt.imshow(phase%np.pi, extent=[-d*res/2,d*res/2,-d*res/2,d*res/2])
# plt.plot(active_radius*np.cos(np.linspace(0,2*np.pi,1000)),active_radius*np.sin(np.linspace(0,2*np.pi,1000)), color='r')
# plt.show()



# Define a generic spline forming a spiral in 3D
S=np.linspace(0,1,10000)
# the z position of the spiral (increasing linearly)
spl_z=0.55+1.0*S
spl_z=0.55+1.3*S

# the radius of the spiral (also increasing linearly)
r=0.0025+S*0.01
r=0.0025+S*0.012


# the linearly increasing angle and the correspondent x and y positions along the spline
theta=S*5*np.pi
spl_x=r*np.cos(theta)
spl_y=r*np.sin(theta)

# segment the spline
splines,ints=spline_segmentation(spl_x,spl_y,spl_z,0.75)

# Random superposition of all spline segments
test=np.zeros((res,res),dtype=complex)

for j in range(len(splines)):
    print(j+1," / ",len(splines))
    phase = spline_to_phase(splines[j])+np.random.random()*2*np.pi
    test+=np.sqrt(ints[j])*pupil_I*np.exp(1j*phase)

final_phase=np.angle(test)

# Create a test field for propagation simulation
test=pupil_I*np.exp(1j*final_phase)

#Prepare an empty array of 100 images for 3d simulation
stack=np.zeros((100,res,res))

# Propagate in Fresnel, keep the x-y size constant at the one of the first plane
for i,z in enumerate(np.linspace(0.50,1.6,100)):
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

# Save the full propagation as tiff
tifffile.imwrite("field_propagation.tif",stack.astype("float32"))

# Show the 3 maximum intensity projection of the array, along the three axes
plt.imshow(np.amax(stack,axis=0),extent=[x_min,x_max,x_min,x_max])
plt.plot(spl_x,spl_y,linestyle='dotted',color='r')
plt.show()
plt.imshow(np.amax(stack,axis=1),extent=[x_min,x_max,1.6,0.50])
plt.plot(spl_x,spl_z,linestyle='dotted',color='r')
plt.show()
plt.imshow(np.amax(stack,axis=2),extent=[x_min,x_max,1.6,0.50])
plt.plot(-spl_y,spl_z,linestyle='dotted',color='r')
plt.show()

