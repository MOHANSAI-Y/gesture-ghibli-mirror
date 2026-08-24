import random
import time
import math
import cv2
import numpy as np

class Particle:
    """
    Represents a single glowing particle/sparkle floating around the portrait.
    """
    def __init__(self, x, y, color=(100, 210, 255)): # Default: soft golden yellow (BGR)
        self.x = float(x)
        self.y = float(y)
        
        # Random initial velocities: drifting slightly upward (negative vy) and outwards
        self.vx = random.uniform(-1.5, 1.5)
        self.vy = random.uniform(-3.0, -0.8)
        
        self.size = random.randint(2, 5)
        self.color = color
        self.alpha = 1.0
        self.decay = random.uniform(0.02, 0.04) # Fades out in ~25-50 frames

    def update(self):
        """
        Updates the position and opacity of the particle.
        Returns False if the particle has completely faded.
        """
        self.x += self.vx
        self.y += self.vy
        
        # Apply slight air resistance
        self.vx *= 0.97
        self.vy += 0.05 # Add very subtle gravity (drifts up, then falls/slows down)
        
        self.alpha -= self.decay
        return self.alpha > 0


class EffectsManager:
    """
    Manages transition opacities, radial glowing backgrounds,
    sparkle particle systems, and pulsing decorative borders.
    """
    def __init__(self):
        self.opacity = 0.0 # Global transition opacity (0.0 to 1.0)
        self.particles = []
        self.last_time = time.time()
        self.pulse_t = 0.0

    def update(self, is_active, center, size):
        """
        Updates the state of transitions, animation clocks, and particles.
        """
        current_time = time.time()
        dt = current_time - self.last_time
        self.last_time = current_time
        
        # Update pulse clock
        self.pulse_t += dt * 4.0
        
        # 1. Update fade transitions (smooth lerp)
        if is_active:
            self.opacity = min(1.0, self.opacity + dt * 4.0) # Fade in over ~0.25 seconds
        else:
            self.opacity = max(0.0, self.opacity - dt * 4.0) # Fade out over ~0.25 seconds

        # 2. Update particles
        # Keep only active particles
        self.particles = [p for p in self.particles if p.update()]

        # 3. Spawn new particles if active
        if is_active and center is not None and size > 0:
            cx, cy = center
            half = size // 2
            
            # Spawn rate based on size
            num_spawns = random.randint(1, 2) if random.random() < 0.7 else 0
            
            for _ in range(num_spawns):
                # Pick a random point on the perimeter of the portrait rectangle
                edge = random.choice(['top', 'bottom', 'left', 'right'])
                if edge == 'top':
                    px = random.randint(cx - half, cx + half)
                    py = cy - half
                elif edge == 'bottom':
                    px = random.randint(cx - half, cx + half)
                    py = cy + half
                elif edge == 'left':
                    px = cx - half
                    py = random.randint(cy - half, cy + half)
                else:
                    px = cx + half
                    py = random.randint(cy - half, cy + half)
                
                # Alternate color: gold or soft light cyan
                color = (150, 220, 255) if random.random() < 0.6 else (255, 235, 180)
                self.particles.append(Particle(px, py, color))

    def draw_glow(self, frame, center, size):
        """
        Draws a soft radial glow behind the portrait before it is overlaid.
        """
        if self.opacity <= 0 or center is None or size <= 0:
            return
            
        cx, cy = center
        
        # Create concentric circles with decreasing opacities for a fast gradient glow
        glow_radius_start = int(size * 0.45)
        glow_radius_end = int(size * 0.75)
        step = max(5, int((glow_radius_end - glow_radius_start) / 6))
        
        for r in range(glow_radius_start, glow_radius_end, step):
            # Calculate alpha based on distance from center (fade out at edge)
            ratio = (r - glow_radius_start) / float(glow_radius_end - glow_radius_start)
            alpha = 0.08 * (1.0 - ratio) * self.opacity
            
            if alpha > 0:
                overlay = frame.copy()
                # Gold-orange circular aura
                cv2.circle(overlay, (cx, cy), r, (120, 200, 255), -1, cv2.LINE_AA)
                cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)

    def draw_border(self, frame, center, size):
        """
        Draws an animated, pulsing, thin magical border around the portrait.
        """
        if self.opacity <= 0 or center is None or size <= 0:
            return
            
        cx, cy = center
        half = size // 2
        
        # Calculate pulse scaling (oscillates between -3 and +3 pixels)
        pulse = int(3 * math.sin(self.pulse_t))
        
        # Border coordinates
        x1 = cx - half - pulse
        y1 = cy - half - pulse
        x2 = cx + half + pulse
        y2 = cy + half + pulse
        
        color = (255, 255, 255) # Pure magical white
        thickness = 1
        
        # Create overlay for transparent border blending
        border_overlay = frame.copy()
        
        # Draw double border lines
        cv2.rectangle(border_overlay, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
        cv2.rectangle(border_overlay, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (120, 220, 255), 1, cv2.LINE_AA) # Outer gold glow line
        
        # Add decorative corner crosshair marks
        mark_len = max(5, int(size * 0.05))
        # Top-left corner markings
        cv2.line(border_overlay, (x1 - 6, y1), (x1 + mark_len, y1), color, 1, cv2.LINE_AA)
        cv2.line(border_overlay, (x1, y1 - 6), (x1, y1 + mark_len), color, 1, cv2.LINE_AA)
        # Top-right corner markings
        cv2.line(border_overlay, (x2 + 6, y1), (x2 - mark_len, y1), color, 1, cv2.LINE_AA)
        cv2.line(border_overlay, (x2, y1 - 6), (x2, y1 + mark_len), color, 1, cv2.LINE_AA)
        # Bottom-left corner markings
        cv2.line(border_overlay, (x1 - 6, y2), (x1 + mark_len, y2), color, 1, cv2.LINE_AA)
        cv2.line(border_overlay, (x1, y2 + 6), (x1, y2 - mark_len), color, 1, cv2.LINE_AA)
        # Bottom-right corner markings
        cv2.line(border_overlay, (x2 + 6, y2), (x2 - mark_len, y2), color, 1, cv2.LINE_AA)
        cv2.line(border_overlay, (x2, y2 + 6), (x2, y2 - mark_len), color, 1, cv2.LINE_AA)

        # Blend border
        cv2.addWeighted(border_overlay, self.opacity * 0.8, frame, 1.0 - (self.opacity * 0.8), 0, frame)

    def draw_particles(self, frame):
        """
        Draws all active floaty sparkles.
        """
        if not self.particles:
            return
            
        h, w = frame.shape[:2]
        
        for p in self.particles:
            px, py = int(p.x), int(p.y)
            # Check screen boundaries
            if 0 <= px < w and 0 <= py < h:
                alpha = p.alpha * self.opacity
                if alpha <= 0:
                    continue
                
                # Sparkle glow: larger semi-transparent circle + smaller bright white core
                overlay = frame.copy()
                cv2.circle(overlay, (px, py), p.size + 2, p.color, -1, cv2.LINE_AA)
                cv2.addWeighted(overlay, alpha * 0.4, frame, 1.0 - (alpha * 0.4), 0, frame)
                
                # Bright center core
                cv2.circle(frame, (px, py), max(1, p.size // 2), (255, 255, 255), -1, cv2.LINE_AA)
