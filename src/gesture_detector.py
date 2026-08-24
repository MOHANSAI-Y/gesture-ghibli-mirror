import math

class GestureDetector:
    """
    Detects hand gestures (pinch, expand, move) and calculates smoothed
    midpoints and sizes for portrait placement.
    """
    def __init__(self, min_pinch_dist=25, max_dist=450, pos_smoothing=0.15, size_smoothing=0.15):
        self.min_pinch_dist = min_pinch_dist
        self.max_dist = max_dist
        self.pos_smoothing = pos_smoothing
        self.size_smoothing = size_smoothing
        
        self.prev_midpoint = None
        self.prev_size = None

    def process(self, hand, frame_w, frame_h):
        """
        Processes a single hand dictionary.
        Returns:
            is_active (bool): True if the fingers are open enough to display the portrait.
            midpoint (tuple): Smoothed (x, y) coordinates for image placement.
            size (int): Smoothed size (width/height) of the portrait.
        """
        if not hand or 'landmarks' not in hand:
            return False, None, None
            
        landmarks = hand['landmarks']
        if len(landmarks) < 21:
            return False, None, None
            
        # Get thumb tip (4) and index tip (8)
        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        
        tx, ty = thumb_tip
        ix, iy = index_tip
        
        # 1. Compute raw midpoint
        raw_mid_x = (tx + ix) / 2.0
        raw_mid_y = (ty + iy) / 2.0
        
        # 2. Compute raw distance (pixels)
        raw_dist = math.sqrt((tx - ix)**2 + (ty - iy)**2)
        
        # 3. Apply position smoothing (Exponential Moving Average)
        if self.prev_midpoint is None:
            smoothed_x = raw_mid_x
            smoothed_y = raw_mid_y
        else:
            smoothed_x = (self.pos_smoothing * raw_mid_x) + ((1.0 - self.pos_smoothing) * self.prev_midpoint[0])
            smoothed_y = (self.pos_smoothing * raw_mid_y) + ((1.0 - self.pos_smoothing) * self.prev_midpoint[1])
            
        self.prev_midpoint = (smoothed_x, smoothed_y)
        
        # 4. Map distance to portrait size
        # We make the portrait size slightly larger than the distance (e.g. 1.3x) to sit nicely
        target_size = raw_dist * 1.3
        
        # Bound the size to prevent extreme scales
        min_size = self.min_pinch_dist * 1.5
        max_size = min(frame_w, frame_h) * 0.8
        target_size = max(min_size, min(target_size, max_size))
        
        # Apply scale/size smoothing
        if self.prev_size is None:
            smoothed_size = target_size
        else:
            smoothed_size = (self.size_smoothing * target_size) + ((1.0 - self.size_smoothing) * self.prev_size)
            
        self.prev_size = smoothed_size
        
        # 5. Determine active state
        # If thumb and index are pinched very close (less than min_pinch_dist),
        # the portrait interaction is considered inactive (disappears).
        is_active = raw_dist > self.min_pinch_dist
        
        return is_active, (int(smoothed_x), int(smoothed_y)), int(smoothed_size)

    def reset(self):
        """
        Resets smoothing history (called when hand tracking is lost).
        """
        self.prev_midpoint = None
        self.prev_size = None
