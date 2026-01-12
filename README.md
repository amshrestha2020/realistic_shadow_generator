# Realistic Shadow Generator

A Python application that generates realistic shadows for foreground objects on a background image. Designed for **photorealistic grounding**, this tool produces high-contrast contact shadows at the feet of objects, preserves the subject silhouette, and applies smooth soft falloff for distant areas.

---

## **Features**

- Automatic extraction of foreground mask (supports RGBA or auto-thresholding)
- Accurate shadow projection based on:
  - Light angle
  - Elevation
- Optional depth map support for realistic 3D warping
- Contact shadow near object feet (dark and sharp)
- Smooth distance-based falloff
- Fast computation using vectorized NumPy operations
- Output images:
  - `composite.png` → final image with shadow applied
  - `shadow_only.png` → shadow alone
  - `mask_debug.png` → foreground mask used

---

## **Requirements**

- Python 3.9+
- Packages:
  - `opencv-python`
  - `numpy`
  - `argparse`
  - `Pillow` (optional, for extended image handling)

Install dependencies via:

```bash
pip install -r requirements.txt
