import numpy as np
import matplotlib.pyplot as plt
plt.gca().set_aspect('equal')
from numpy.fft import fft2, fftshift, fftfreq
from skimage.transform import resize, rotate
from scipy.integrate import cumulative_trapezoid
import tifffile


# System parameters
res = 1024 #resolution of the simulation
d = 10 * 1e-6 #pixel size
lam = 633 * 1e-9 #wavelength
gauss_sigma = 3000 * 1e-3 #Beam waist of the illumination
active_radius = 2.56 * 1e-3 #radius of pupil hard cut


# Coordinates of each pixel at the SLM plane, in 1D and 2D
slm_coords_1d = np.linspace(-1, 1, res) * res * d * 0.5
slm_coords_x, slm_coords_y = np.meshgrid(slm_coords_1d, slm_coords_1d)

# List of pixels within the pupil aperture, in 1D and 2D
active_area=np.where(slm_coords_x ** 2 + slm_coords_y ** 2<active_radius**2)
active_segment=np.where(np.abs(slm_coords_1d)<active_radius)

# Array with the light intensity at the SLM
pupil_I=np.zeros((res,res))
pupil_I[active_area] = np.exp(-(slm_coords_x ** 2 + slm_coords_y ** 2)/gauss_sigma**2)[active_area]

# Linear coordinate along a single spline segment: the uncommented line compensates for non-uniform illumination,
# switching to the uncommented one doesn't correct.
# In both cases s goes from -1 to 1 within the hard edge aperture
# s=(-1+np.cumsum(np.sum(pupil_I**2,axis=0)/np.sum(pupil_I**2)*2))[active_segment]
# s=(slm_coords_1d/active_radius)[active_segment]
s=np.linspace(-1,1,50)


# Code "adapted" (read: stolen) from Marco's lecture on Fresnel propagation
#-----------------------------------------------------------------------------------------------------------
freqs = fftshift(fftfreq(res, d))

def propagate(field,z):
    coords_1d = lam * z * freqs
    field_curved = field * np.exp(1j * (np.pi / (lam * z)) * (slm_coords_x ** 2 + slm_coords_y ** 2))
    return fftshift(fft2(fftshift(field_curved)))/(lam * z), coords_1d

#-----------------------------------------------------------------------------------------------------------


# Function that segments a long spline in a sequence of spline segments with limited curvature and using
# the parametric variable s defined before.
def spline_segmentation(x,y,z,cos_thresh):
    #convert the spline in a single array instead of three
    vector_spline=np.stack([x,y,z])
    #compute the x-y versor arrays in each point of the spline, as the array of the derivatives of the x(S) and y(S)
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
        out_spline=np.zeros((3,s.shape[0]))
        print(out_spline.shape, new_s.shape, old_s.shape, break_index)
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

    out_spline = np.zeros((3, s.shape[0]))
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
    x = spline[0, :]
    y = -spline[1, :]
    z = spline[2, :]

    # compute the average angle in the x-y plane along the curve, and rotate the coordinates so that the spline is as
    avg_angle = np.arctan2(y[0]-y[-1],x[0]-x[-1])+np.pi

    rot_x_coord = slm_coords_x[active_area] * np.cos(avg_angle) + slm_coords_y[active_area] * np.sin(avg_angle)
    assign_segm = ((((rot_x_coord/active_radius)+1)/2)*s.shape[0]).astype("int")



    phase=np.zeros((res,res))
    #add a phase term equal to the distance between the pixel and the focus location
    phase[active_area] =-(np.sqrt((slm_coords_y[active_area]-y[assign_segm])**2+(slm_coords_x[active_area]-x[assign_segm])**2+z[assign_segm]**2)/lam)*2*np.pi
    #add a piston term equal to the distance of the focus point to the ceter of the slm
    phase[active_area] +=(np.sqrt(y[assign_segm]**2+x[assign_segm]**2+z[assign_segm]**2)/lam)*2*np.pi
    phase=phase%(2*np.pi)

    # plt.imshow((phase+np.pi)%(2*np.pi))
    # plt.show()

    return phase




# Define a generic spline forming a spiral in 3D
S=np.linspace(0,1,10000)
# the z position of the spiral (increasing linearly)
spl_z=0.6+S*0.3

# the radius of the spiral (also increasing linearly)
r=0.005

# the linearly increasing angle and the correspondent x and y positions along the spline
theta=S*2*np.pi
spl_x=r*np.cos(theta)
spl_y=r*np.sin(theta)

# segment the spline
splines,ints=spline_segmentation(spl_x,spl_y,spl_z,0.9)

# Random superposition of all spline segments
test=np.zeros((res,res),dtype=complex)




for j in range(len(splines)):
    print(j+1," / ",len(splines))
    phase = spline_to_phase(splines[j])+np.random.random()*2*np.pi
    test+=np.sqrt(ints[j])*pupil_I*np.exp(1j*phase)


    #Prepare an empty array of 100 images for 3d simulation
    stack=np.zeros((100,res,res))

    # Propagate in Fresnel, keep the x-y size constant at the one of the first plane
    if j==len(splines)-1:
        for i,z in enumerate(np.linspace(np.amin(spl_z),np.amax(spl_z),100)):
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
        plt.imshow(np.amax(stack,axis=1),extent=[x_min,x_max,np.amax(spl_z),np.amin(spl_z)])
        plt.plot(spl_x,spl_z,linestyle='dotted',color='r')
        plt.show()
        plt.imshow(np.amax(stack,axis=2),extent=[x_min,x_max,np.amax(spl_z),np.amin(spl_z)])
        plt.plot(-spl_y,spl_z,linestyle='dotted',color='r')
        plt.show()