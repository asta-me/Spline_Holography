"""
Wireframe CGH with WCSGS loop + Fourier line phase model.

This script keeps the WCSGS structure (points + lines + iterative phase updates),
but replaces the single-line phase law with the Fourier closed-form line kernel:

U_line(x,y) = L * exp(i*Phi0) * sinc((L/2)*g)
Phi0 = (2*pi/(lam*f))*(x_c*x + y_c*y) - (pi/(lam*f^2))*z_c*r^2
g    = (2*pi/(lam*f))*(a*x + b*y)     - (pi/(lam*f^2))*c*r^2

Only angle(U_line) is used inside the WCSGS loop, analogous to wcsgs_lines.py.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import fft as sfft
from scipy.special import fresnel
from PIL import Image
import tifffile


def usinc(s):
	"""Unnormalized sinc: sin(s)/s."""
	return np.sinc(s / np.pi)


def line_phase_fourier_spread(xp, yp, rp2, p0, p1, k1, k2, spread):
	"""Phase map of one line using the v3 spread/chirp formulation."""
	center = 0.5 * (p0 + p1)
	vec = p1 - p0
	length = np.linalg.norm(vec)
	if length <= 1e-15:
		return np.zeros_like(xp), 0.0

	a, b, c = vec / length
	x_c, y_c, z_c = center

	phi0 = k1 * (x_c * xp + y_c * yp) - k2 * z_c * rp2
	g = k1 * (a * xp + b * yp) - k2 * c * rp2

	spread = float(np.clip(spread, 0.0, 1.0))
	if spread <= 1e-12:
		u_line = length * np.exp(1j * phi0) * usinc(0.5 * length * g)
		return np.angle(u_line), 0.0

	gmax = np.max(np.abs(g))
	chi = spread * (2.0 * gmax / length)
	if chi <= 1e-16:
		u_line = length * np.exp(1j * phi0) * usinc(0.5 * length * g)
		return np.angle(u_line), 0.0

	s = np.sqrt(chi / np.pi)
	S1, C1 = fresnel(s * (-length / 2.0 + g / chi))
	S2, C2 = fresnel(s * (length / 2.0 + g / chi))
	fr = (C2 - C1) + 1j * (S2 - S1)
	u_line = np.exp(1j * phi0) * np.exp(-1j * g**2 / (2.0 * chi)) * np.sqrt(np.pi / chi) * fr
	return np.angle(u_line), chi


def rotation_matrix_xyz(rx, ry, rz):
	"""Rotation matrix from XYZ intrinsic rotations (degrees)."""
	cx, sx = np.cos(rx*np.pi/180.0), np.sin(rx*np.pi/180.0)
	cy, sy = np.cos(ry*np.pi/180.0), np.sin(ry*np.pi/180.0)
	cz, sz = np.cos(rz*np.pi/180.0), np.sin(rz*np.pi/180.0)

	rx_m = np.array([[1.0, 0.0, 0.0],
					 [0.0, cx, -sx],
					 [0.0, sx, cx]])
	ry_m = np.array([[cy, 0.0, sy],
					 [0.0, 1.0, 0.0],
					 [-sy, 0.0, cy]])
	rz_m = np.array([[cz, -sz, 0.0],
					 [sz, cz, 0.0],
					 [0.0, 0.0, 1.0]])
	return rz_m @ ry_m @ rx_m


def make_rotated_cube(side=2.2e-3, center=(0.0, 0.0, 0.0),
					  rot_deg=(20.0, -15.0, 30.0)):
	"""Return cube vertices (8x3) and edges (12x2) as points+lines arrays."""
	h = side / 2.0
	vertices = np.array([
		[-h, -h, -h],
		[h, -h, -h],
		[h, h, -h],
		[-h, h, -h],
		[-h, -h, h],
		[h, -h, h],
		[h, h, h],
		[-h, h, h],
	], dtype=float)

	edges = np.array([
		[0, 1], [1, 2], [2, 3], [3, 0],
		[4, 5], [5, 6], [6, 7], [7, 4],
		[0, 4], [1, 5], [2, 6], [3, 7],
	], dtype=int)

	# rx, ry, rz = np.deg2rad(rot_deg)
	rx, ry, rz = rot_deg
	rot = rotation_matrix_xyz(rx, ry, rz)
	points = (vertices @ rot.T) + np.asarray(center, dtype=float)
	return points, edges



def wcsgs_wireframe_fourier(points, lines, d, lam, f, res, iters, sub,
							cover_randomly=False, circular_pupil=True,
							seed=123, spread=0.95):
	"""
	WCSGS-like line superposition with Fourier line phase.

	Inputs:
		points: (N,3) [m] target vertices in reconstruction space
		lines: (M,2) int index pairs over points
		d: SLM pixel size [m]
		lam: wavelength [m]
		f: focal length [m]
		res: SLM pixels (res x res)
		iters: GS/WCSGS iterations
		sub: compressed update fraction in (0,1]
	Returns:
		hologram: (res,res) phase mask [rad]
		pupil_mask: (res,res) bool
	"""
	np.random.seed(seed)

	xs, ys = np.meshgrid(np.linspace(-1.0, 1.0, res), np.linspace(-1.0, 1.0, res))
	if circular_pupil:
		pupil_mask = (xs**2 + ys**2) < 1.0
	else:
		pupil_mask = np.ones((res, res), dtype=bool)

	pupil_coords = np.where(pupil_mask)
	xp = xs[pupil_coords] * d * float(res) / 2.0
	yp = ys[pupil_coords] * d * float(res) / 2.0
	rp2 = xp**2 + yp**2

	k1 = 2.0 * np.pi / (lam * f)
	k2 = np.pi / (lam * f**2)

	n_lines = lines.shape[0]
	pists = np.random.random(n_lines) * 2.0 * np.pi

	coordslist = np.arange(pupil_coords[0].shape[0])
	np.random.shuffle(coordslist)

	slm_lines_phase = np.zeros((n_lines, pupil_coords[0].shape[0]), dtype=float)

	for line_index, line in enumerate(lines):
		p0 = points[line[0]]
		p1 = points[line[1]]
		line_phase, _ = line_phase_fourier_spread(
			xp=xp,
			yp=yp,
			rp2=rp2,
			p0=p0,
			p1=p1,
			k1=k1,
			k2=k2,
			spread=spread,
		)
		slm_lines_phase[line_index, :] = line_phase

	for _ in range(iters):
		coordslist = np.roll(coordslist, int(coordslist.shape[0] * sub))
		sparse_coords = coordslist[:int(coordslist.shape[0] * sub)]

		slm_total_field = np.sum(
			np.exp(1j * (slm_lines_phase[:, sparse_coords] + pists[:, None])),
			axis=0,
		) / float(pupil_coords[0].shape[0])
		slm_total_phase = np.angle(slm_total_field)

		spot_fields = np.sum(
			np.exp(1j * (slm_total_phase[None, :] - slm_lines_phase[:, sparse_coords])),
			axis=1,
		) / float(pupil_coords[0].shape[0])
		pists = np.angle(spot_fields)

	slm_total_field = np.sum(
		np.exp(1j * (slm_lines_phase + pists[:, None])),
		axis=0,
	) / float(pupil_coords[0].shape[0])
	slm_total_phase = np.angle(slm_total_field)

	spot_fields = np.sum(
		np.exp(1j * (slm_total_phase[None, :] - slm_lines_phase)),
		axis=1,
	) / float(pupil_coords[0].shape[0])
	pists = np.angle(spot_fields)
	ints = np.abs(spot_fields)**2

	sqrt_ints = np.sqrt(np.maximum(ints, 1e-16))
	weights = np.ones(n_lines) / float(n_lines)
	weights *= np.mean(sqrt_ints) / sqrt_ints
	weights /= np.sum(weights)

	slm_total_field = np.sum(
		weights[:, None] * np.exp(1j * (slm_lines_phase + pists[:, None])),
		axis=0,
	) / float(pupil_coords[0].shape[0])
	slm_total_phase = np.angle(slm_total_field)

	if cover_randomly:
		hologram = np.random.uniform(-np.pi, np.pi, (res, res))
	else:
		hologram = np.zeros((res, res), dtype=float)

	hologram[pupil_coords] = slm_total_phase
	return hologram, pupil_mask


def reconstruct_intensity(phase_holo, pupil_mask, lam, f, d, pad=2):
	"""Fraunhofer reconstruction from phase-only SLM hologram."""
	res = phase_holo.shape[0]
	field = pupil_mask.astype(float) * np.exp(1j * phase_holo)

	py, px = field.shape[0] // 2, field.shape[1] // 2
	field_pad = np.pad(field, ((pad * py, pad * py), (pad * px, pad * px)), mode='constant')

	ff = sfft.fftshift(sfft.fft2(sfft.ifftshift(field_pad), norm='ortho'))
	intensity = np.abs(ff)**2

	nout = field_pad.shape[0]
	dxo = lam * f / (nout * d)
	xo = (np.arange(nout) - nout / 2.0) * dxo
	yo = (np.arange(nout) - nout / 2.0) * dxo
	return intensity, xo, yo


def reconstruct_intensity_defocus(phase_holo, pupil_mask, lam, f, d, z_defocus, pad=2):
	"""Fraunhofer reconstruction with defocus (propagation around focal plane)."""
	res = phase_holo.shape[0]
	xs, ys = np.meshgrid(np.linspace(-d*res/2, d*res/2, res), np.linspace(-d*res/2, d*res/2, res))
	rp2 = xs**2 + ys**2
	
	# Defocus phase: quadratic term for propagation away from focal plane
	k2 = np.pi / (lam * f**2)
	defocus_phase = -k2 * z_defocus * rp2
	
	field = pupil_mask.astype(float) * np.exp(1j * (phase_holo + defocus_phase))

	py, px = field.shape[0] // 2, field.shape[1] // 2
	field_pad = np.pad(field, ((pad * py, pad * py), (pad * px, pad * px)), mode='constant')

	ff = sfft.fftshift(sfft.fft2(sfft.ifftshift(field_pad), norm='ortho'))
	intensity = np.abs(ff)**2

	nout = field_pad.shape[0]
	dxo = lam * f / (nout * d)
	xo = (np.arange(nout) - nout / 2.0) * dxo
	yo = (np.arange(nout) - nout / 2.0) * dxo
	return intensity, xo, yo

lam = 532e-9
d = 8e-6
f = 50e-3
res = 1080
iters = 1
sub = 0.12
spread = 0.95

points, lines = make_rotated_cube(
	side=1e-3,
	center=(0.0, 0.0, 0.0),
	# rot_deg=(24.0, -18.0, 35.0),
	rot_deg=(30, 10, 30),
)

hologram, pupil_mask = wcsgs_wireframe_fourier(
	points=points,
	lines=lines,
	d=d,
	lam=lam,
	f=f,
	res=res,
	iters=iters,
	sub=sub,
	cover_randomly=False,
	circular_pupil=True,
	spread=spread,
)

intensity, xo, yo = reconstruct_intensity(hologram, pupil_mask, lam, f, d, pad=1)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
ax[0].imshow(hologram, cmap='twilight', aspect='equal')
ax[0].set_title('SLM phase hologram')
ax[0].set_xlabel('x [px]')
ax[0].set_ylabel('y [px]')

ax[1].imshow((intensity / np.max(intensity)), cmap='inferno', aspect='equal')
ax[1].set_title('Reconstructed wireframe cube (Fourier)')
ax[1].set_xlabel("x' [mm]")
ax[1].set_ylabel("y' [mm]")

plt.tight_layout()
plt.show()


# ==================== Z-SWIPE PROPAGATION: CREATE MULTI-FRAME TIFF ====================
print("\nGenerating z-swipe propagation around focal plane...")

# Defocus parameters
z_max = 2.5e-3    # ±2.5 mm around focus (z=0 is the focal plane)
n_frames = 10     # Number of frames from -z_max to +z_max

# Generate z defocus distances
z_defocus = np.linspace(-z_max, z_max, n_frames)

# Separate float32 stack (for tifffile) and uint8 PIL list (for animated/multi-frame TIFF)
stack_float32 = np.zeros((n_frames, 3240, 3240), dtype=np.float32)
frames_uint8 = []

for i, z in enumerate(z_defocus):
    print(f"  Frame {i+1}/{n_frames}: z = {z*1e3:+.1f} mm", end='\r')

    # Reconstruct with defocus
    intensity_z, xo_z, yo_z = reconstruct_intensity_defocus(hologram, pupil_mask, lam, f, d, z_defocus=z)

    # Normalize per frame (guard against all-zero max)
    max_val = np.max(intensity_z)
    intensity_z_norm = intensity_z / max_val if max_val > 0 else np.zeros_like(intensity_z)

    stack_float32[i] = intensity_z_norm.astype(np.float32)

    # Convert to 8-bit image
    frame_uint8 = np.clip(intensity_z_norm * 255, 0, 255).astype(np.uint8)
    frames_uint8.append(Image.fromarray(frame_uint8, mode='L'))

# Save 32-bit float stack
tifffile.imwrite("propagation_float.tif", stack_float32)

# Save 8-bit multi-frame TIFF
output_filename = "z_swipe_propagation_2.tiff"
frames_uint8[0].save(
    output_filename,
    save_all=True,
    append_images=frames_uint8[1:],
    duration=150,  # Duration per frame in ms
    loop=0,        # Infinite loop
)

print(f"\n✓ Z-swipe TIFF saved: {output_filename}")
print(f"  Frames: {n_frames}")
print(f"  Z-range: {-z_max*1e3:+.1f} to {z_max*1e3:+.1f} mm (around focal plane at z=0)")
print(f"  Frame size: {frames_uint8[0].size[0]}x{frames_uint8[0].size[1]} pixels")
