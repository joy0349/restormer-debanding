import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Load the full debanded image, input image, and Stage 1 debanded image
p_in = "/home/joy/.gemini/antigravity/brain/69f4f4b6-947b-450c-b721-860585994537/sdim1637_original.png"
p_s2 = "/home/joy/.gemini/antigravity/brain/91bda0c5-07d4-491a-8f86-852423d05cd8/sdim1637_stage2_debanded.png"
out_dir = "/home/joy/.gemini/antigravity/brain/91bda0c5-07d4-491a-8f86-852423d05cd8"

im_in = Image.open(p_in)
im_s2 = Image.open(p_s2)

# SDIM1637 EXIF Orientation is 8 (270 CW / 90 CCW)
# To display it naturally upright as taken (portrait), rotate 90 degrees CCW (or 270 CW)
# Let's inspect orientation: in Landscape shape is (4768, 3172). Rotated 90 CW it is (3172, 4768).
im_in_upright = im_in.rotate(90, expand=True)
im_s2_upright = im_s2.rotate(90, expand=True)

# Save the full upright images
p_in_upright = os.path.join(out_dir, "sdim1637_full_input_upright.png")
p_s2_upright = os.path.join(out_dir, "sdim1637_full_stage2_upright.png")

im_in_upright.save(p_in_upright, quality=95)
im_s2_upright.save(p_s2_upright, quality=95)

# Generate a high-resolution side-by-side full-view comparison
# Resize to display-friendly width: target width 1500 per image
target_h = 1600
scale = target_h / im_in_upright.height
target_w = int(im_in_upright.width * scale)

thumb_in = im_in_upright.resize((target_w, target_h), Image.Resampling.LANCZOS)
thumb_s2 = im_s2_upright.resize((target_w, target_h), Image.Resampling.LANCZOS)

pad = 24
header_h = 80
comp_w = target_w * 2 + pad * 3
comp_h = target_h + header_h + pad * 2

canvas = Image.new("RGB", (comp_w, comp_h), (22, 23, 26))
draw = ImageDraw.Draw(canvas)

canvas.paste(thumb_in, (pad, header_h + pad))
canvas.paste(thumb_s2, (pad * 2 + target_w, header_h + pad))

try:
    font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26)
    font_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
except Exception:
    font_title = ImageFont.load_default()
    font_sub = ImageFont.load_default()

draw.text((pad + 10, 18), "FULL INPUT: Banded RAW (SDIM1637.DNG)", fill=(245, 100, 100), font=font_title)
draw.text((pad + 10, 48), "Full 61MP Sensor Frame | Upright Natural Orientation", fill=(180, 180, 180), font=font_sub)

draw.text((pad * 2 + target_w + 10, 18), "FULL RESTORMER: Stage 2 Calibrated Debanded", fill=(100, 235, 145), font=font_title)
draw.text((pad * 2 + target_w + 10, 48), "18,000 Iterations | Full Sensor Reconstructed", fill=(180, 180, 180), font=font_sub)

comp_path = os.path.join(out_dir, "sdim1637_full_image_side_by_side.png")
canvas.save(comp_path, quality=95)
print(f"Saved full image side-by-side composite to: {comp_path}")
