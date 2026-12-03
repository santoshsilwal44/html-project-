import numpy as np
from PIL import Image

# Settings
IMAGE_PATH = "muzan.jpg"
OUTPUT_GIF = "muzan_bw_once.gif"
TARGET_WIDTH = 480
SCALE = 2
ANIM_FRAMES = 55      # Frames for the pixel assembly motion
HOLD_MS = 5000        # Hold the finished photo for 5 seconds (5000 ms)

# 1. Load image, keep exact aspect ratio, and auto-calibrate contrast
orig = Image.open(IMAGE_PATH).convert("L")
W = TARGET_WIDTH
H = int(W * (orig.height / orig.width))
img = orig.resize((W, H), Image.Resampling.LANCZOS)

arr = np.asarray(img, dtype=np.float32)
p2, p98 = np.percentile(arr, (2, 98))
arr = np.clip((arr - p2) / max(1.0, (p98 - p2)) * 255.0, 0, 255)
arr = (arr / 255.0) ** 0.88 * 255.0

# 2. Floyd-Steinberg Dithering for crisp photographic detail
dithered_img = Image.fromarray(arr.astype(np.uint8), mode="L").convert(
    "1", dither=Image.Dither.FLOYDSTEINBERG
)
binary = np.asarray(dithered_img, dtype=bool)

# 3. Get target (x, y) coordinates of all white pixels
ty, tx = np.where(binary)
num_pixels = len(tx)

rng = np.random.default_rng(42)
sx = rng.uniform(0, W - 1, size=num_pixels)
sy = rng.uniform(0, H - 1, size=num_pixels)
delays = (tx / W) * 0.35 + rng.uniform(0, 0.25, size=num_pixels)

frames = []
durations = []

for f in range(ANIM_FRAMES):
    t = f / (ANIM_FRAMES - 1)
    progress = np.clip((t - delays) / (1.0 - delays), 0.0, 1.0)
    ease = 1.0 - (1.0 - progress) ** 4

    cx = np.round(sx + (tx - sx) * ease).astype(int)
    cy = np.round(sy + (ty - sy) * ease).astype(int)

    valid = (cx >= 0) & (cx < W) & (cy >= 0) & (cy < H)
    canvas = np.zeros((H, W), dtype=np.uint8)
    canvas[cy[valid], cx[valid]] = 255

    frame_img = Image.fromarray(canvas, mode="L").resize(
        (W * SCALE, H * SCALE), Image.Resampling.NEAREST
    )
    frames.append(frame_img)
    durations.append(33)  # ~30 FPS during movement

# Hold the final completed frame for 5 seconds
durations[-1] = HOLD_MS

# Omit 'loop' parameter so the GIF stops automatically after playing once
frames[0].save(
    OUTPUT_GIF,
    save_all=True,
    append_images=frames[1:],
    duration=durations,
)

print(f"Done! Saved {OUTPUT_GIF} (plays once, holds final photo for {HOLD_MS/1000}s)")
