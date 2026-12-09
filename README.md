# Spline Holography Experiments

This repository contains experimental code for generating and testing holograms using spline curves and analytic line segments in the Fourier plane. The goal is to explore new methods for creating holographic patterns, comparing curve-based approaches with straight-line and wireframe methods.

## Project Status

**Work in Progress:**
- The codebase is experimental and under active development.
- Current methods are not yet fully functional or optimized.
- Results may be inconsistent or imperfect as we iterate on new ideas.

## Repository Structure

### [Spline and curve experiments](spline_curve/)

- `holosplines_*.py`: All versions of spline-based hologram generation.
- `non_paraxial_version.py`: Non-paraxial spline implementation.
- `test_golub_curve.py`, `test_golub_straight.py`: Curve and straight-line focusator experiments, kept together for comparison.
- `Test_illuminazioni.py`, `Test_phase_rotation.py`: Illumination and phase-rotation experiments supporting the spline work.
- `spline_3d.png`, `final_phase_veramente.bmp`: Related images.

### [Fourier line and wireframe experiments](linee_fourier/)

- `wireframe_fourier_v1.py` through `wireframe_fourier_v4.py`: Analytic Fourier line kernels and wireframe holograms.
- `test_claude.py` and `test_claude_v2.py` through `test_claude_v8.py`: Fourier line experiments, including chirp spreading, axial tilt, and intensity uniformity.
- [wireframe_fourier_theory.md](linee_fourier/wireframe_fourier_theory.md): Theory, implementation notes, and code map.
- `preview.png`: Line reconstruction preview.

The scripts are standalone experiments, not an automated test suite. Run each script
from its own folder so relative output paths keep generated files with that experiment:

```powershell
cd spline_curve
python holosplines_marco.py
```

For Fourier experiments, start from the repository root instead:

```powershell
cd linee_fourier
python wireframe_fourier_v4.py
```

All `.tif` and `.tiff` files (including uppercase extensions) remain local and are
ignored by Git in both folders. Existing local propagation TIFFs are in `linee_fourier/`.

## Goals

- Investigate the use of splines for hologram generation.
- Compare results with traditional straight-line methods.
- Develop new algorithms and refine existing ones for better performance.

## Contributing

Contributions, suggestions, and feedback are welcome! Please open an issue or submit a pull request if you have ideas or improvements.

## Disclaimer

This project is experimental and not yet ready for production use. Expect bugs and incomplete features.

---

