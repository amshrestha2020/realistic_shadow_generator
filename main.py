import cv2
import numpy as np
import math
import argparse
import os

def load_image(path, grayscale=False):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Image not found: {path}")
    if grayscale:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img

def extract_alpha_mask(fg):
    """Extract alpha mask; fallback to threshold if no alpha."""
    if fg.shape[2] == 4:
        return fg[:, :, 3]
    gray = cv2.cvtColor(fg, cv2.COLOR_BGR2GRAY)
    mask = cv2.adaptiveThreshold(gray, 255,
                                 cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, 31, 5)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.medianBlur(mask, 7)
    return mask

def project_shadow(mask, angle, elevation, max_length=400):
    """Project shadow with silhouette preservation."""
    h, w = mask.shape
    shadow = np.zeros_like(mask, dtype=np.uint8)

    angle_rad = math.radians(angle)
    elev_rad = math.radians(max(elevation, 1))
    dx = math.cos(angle_rad)
    dy = math.sin(angle_rad)
    length = int(max_length / max(math.tan(elev_rad), 0.001))

    ys, xs = np.nonzero(mask)
    for i in range(1, length, 2):  # step 2 for speed
        shift_x = np.clip((xs + int(dx * i)), 0, w - 1)
        shift_y = np.clip((ys + int(dy * i)), 0, h - 1)
        shadow[shift_y, shift_x] = 255

    # Add contact shadow at feet: bottom 10% of silhouette
    ys_bottom = h - 1 - np.argmax(mask[::-1, :], axis=0)
    ys_bottom = np.clip(ys_bottom, 0, h - 1)
    for x in range(w):
        y = ys_bottom[x]
        shadow[y:y+3, x] = 255  # 3-pixel thick contact shadow

    return shadow

def apply_depth_warp(shadow, depth_map, strength=40):
    depth_norm = depth_map.astype(np.float32) / 255.0
    shift_amounts = (depth_norm.mean(axis=1) * strength).astype(int)
    warped = np.zeros_like(shadow)
    h, _ = shadow.shape
    for y in range(h):
        warped[y] = np.roll(shadow[y], shift_amounts[y])
    return warped

def distance_falloff(shadow):
    """Apply distance-based opacity decay, preserving contact shadow."""
    dist = cv2.distanceTransform(255 - shadow, cv2.DIST_L2, 5)
    dist /= (dist.max() + 1e-5)
    alpha = np.clip(1 - dist * 2.0, 0, 1)  # stronger falloff
    contact_mask = shadow.copy()
    contact_mask[contact_mask > 0] = 1  # preserve dark contact
    return (shadow.astype(np.float32) * alpha * contact_mask).astype(np.uint8)

def variable_blur(shadow):
    """Blur shadow: sharp near contact, soft at edges."""
    h, w = shadow.shape
    sigma = max(1, min(h, w) / 150)
    return cv2.GaussianBlur(shadow, (0, 0), sigmaX=sigma, sigmaY=sigma)

def composite(bg, fg, fg_mask, shadow):
    shadow_alpha = (shadow.astype(np.float32) / 255.0) * 0.8
    fg_alpha = fg_mask.astype(np.float32) / 255.0

    bg_shadowed = bg.astype(np.float32) * (1 - shadow_alpha[:, :, None])
    final = fg.astype(np.float32) * fg_alpha[:, :, None] + bg_shadowed * (1 - fg_alpha[:, :, None])
    return np.clip(final, 0, 255).astype(np.uint8)

def main(args):
    os.makedirs("output", exist_ok=True)

    fg = load_image(args.foreground)
    bg = load_image(args.background)
    depth = load_image(args.depth, grayscale=True) if args.depth else None

    fg_mask = extract_alpha_mask(fg)
    shadow = project_shadow(fg_mask, angle=args.angle, elevation=args.elevation)
    if depth is not None:
        shadow = apply_depth_warp(shadow, depth)
    shadow = distance_falloff(shadow)
    shadow = variable_blur(shadow)

    final = composite(bg, fg, fg_mask, shadow)

    cv2.imwrite("output/composite.png", final)
    cv2.imwrite("output/shadow_only.png", shadow)
    cv2.imwrite("output/mask_debug.png", fg_mask)
    print("[INFO] Images saved in output/ folder.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--foreground", default="input/foreground.png")
    parser.add_argument("--background", default="input/background.png")
    parser.add_argument("--depth", default=None)
    parser.add_argument("--angle", type=float, default=45)
    parser.add_argument("--elevation", type=float, default=30)
    args = parser.parse_args()
    main(args)
