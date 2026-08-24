import cv2
import numpy as np

def draw_drop_shadow(background, center_x, center_y, size, opacity):
    """
    Draws a realistic soft-edged dark drop shadow offset from the center
    to simulate depth, casting a physical shadow on the background/user.
    """
    bg_h, bg_w = background.shape[:2]
    
    # Offset shadow down and right (simulating an upper-left overhead light source)
    scx = center_x + int(size * 0.02)
    scy = center_y + int(size * 0.05)
    
    # Concentric rings of shadow with decreasing opacities for a smooth fade
    max_r = int(size * 0.52)
    min_r = int(size * 0.40)
    step = max(2, int((max_r - min_r) / 5))
    
    for r in range(min_r, max_r, step):
        ratio = (r - min_r) / float(max_r - min_r)
        alpha = 0.18 * (1.0 - ratio) * opacity
        if alpha > 0:
            # Bounds checking for the local shadow drawing
            x1 = max(0, scx - r)
            y1 = max(0, scy - r)
            x2 = min(bg_w, scx + r)
            y2 = min(bg_h, scy + r)
            
            if (x2 - x1) <= 0 or (y2 - y1) <= 0:
                continue
                
            # Perform alpha blend of the black shadow circle locally
            sub_bg = background[y1:y2, x1:x2]
            shadow_mask = sub_bg.copy()
            cv2.circle(shadow_mask, (scx - x1, scy - y1), r, (10, 10, 15), -1, cv2.LINE_AA)
            cv2.addWeighted(shadow_mask, alpha, sub_bg, 1.0 - alpha, 0, sub_bg)


def apply_glass_reflection(resized_overlay):
    """
    Applies a diagonal glossy glass sheen reflection over the resized BGR+A image
    to give the floating portrait a premium, glass-like texture.
    """
    rh, rw = resized_overlay.shape[:2]
    
    # Highlight layer with alpha
    highlight = np.zeros((rh, rw, 4), dtype=np.uint8)
    
    # Main thick diagonal gloss band
    pts1 = np.array([
        [int(rw * 0.15), rh],
        [int(rw * 0.35), rh],
        [rw, int(rh * 0.35)],
        [rw, int(rh * 0.15)]
    ], dtype=np.int32)
    cv2.fillPoly(highlight, [pts1], (255, 255, 255, 30)) # Very subtle sheen (alpha=30)
    
    # Thin secondary parallel gloss stripe
    pts2 = np.array([
        [int(rw * 0.45), rh],
        [int(rw * 0.50), rh],
        [rw, int(rh * 0.50)],
        [rw, int(rh * 0.45)]
    ], dtype=np.int32)
    cv2.fillPoly(highlight, [pts2], (255, 255, 255, 20))
    
    # Blend highlight only over the Ghibli portrait's active alpha channel mask
    mask = resized_overlay[:, :, 3] > 0
    
    overlay_bgr = resized_overlay[:, :, :3]
    highlight_bgr = highlight[:, :, :3]
    highlight_alpha = (highlight[:, :, 3:4] / 255.0)
    
    # Blend BGR colors: (1 - alpha)*overlay + alpha*white
    blended_bgr = (1.0 - highlight_alpha) * overlay_bgr + highlight_alpha * highlight_bgr
    resized_overlay[:, :, :3][mask] = blended_bgr.astype(np.uint8)[mask]
    
    return resized_overlay


def overlay_transparent_image(background, overlay, center_x, center_y, size, opacity=1.0):
    """
    Overlays a 4-channel PNG (BGR + Alpha) image onto a 3-channel BGR background
    at a specific center location and scaled to a specific size.
    
    Includes drop shadow generation, glassy reflections, and out-of-screen safety.
    """
    if overlay is None or background is None or size <= 0:
        return background

    # 1. Draw depth drop-shadow first
    draw_drop_shadow(background, center_x, center_y, size, opacity)

    # 2. Resize overlay to the target size
    orig_h, orig_w = overlay.shape[:2]
    if size < orig_w:
        resized = cv2.resize(overlay, (size, size), interpolation=cv2.INTER_AREA)
    else:
        resized = cv2.resize(overlay, (size, size), interpolation=cv2.INTER_CUBIC)
        
    # 3. Apply glassy sheen texture reflections
    resized = apply_glass_reflection(resized)

    rh, rw = resized.shape[:2]
    bg_h, bg_w = background.shape[:2]

    # 4. Compute top-left corner coordinates
    x_offset = center_x - rw // 2
    y_offset = center_y - rh // 2

    # 5. Calculate overlap boundaries with off-screen clipping protection
    x1 = max(0, x_offset)
    y1 = max(0, y_offset)
    x2 = min(bg_w, x_offset + rw)
    y2 = min(bg_h, y_offset + rh)

    # Calculate coordinates within the resized overlay image
    ox1 = x1 - x_offset
    oy1 = y1 - y_offset
    ox2 = ox1 + (x2 - x1)
    oy2 = oy1 + (y2 - y1)

    # Verify overlap existence
    if (x2 - x1) <= 0 or (y2 - y1) <= 0:
        return background

    # 6. Perform alpha blending
    bg_crop = background[y1:y2, x1:x2]
    overlay_crop = resized[oy1:oy2, ox1:ox2]

    if overlay_crop.shape[2] == 4:
        overlay_bgr = overlay_crop[:, :, :3]
        overlay_alpha = (overlay_crop[:, :, 3:4] / 255.0) * opacity
        blended = (1.0 - overlay_alpha) * bg_crop + overlay_alpha * overlay_bgr
        background[y1:y2, x1:x2] = blended.astype(np.uint8)
    else:
        if opacity >= 1.0:
            background[y1:y2, x1:x2] = overlay_crop
        else:
            blended = (1.0 - opacity) * bg_crop + opacity * overlay_crop
            background[y1:y2, x1:x2] = blended.astype(np.uint8)

    return background
