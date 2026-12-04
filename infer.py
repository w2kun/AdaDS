"""Run AdaDS on one RGB image and a low-resolution depth prompt."""
import argparse

import numpy as np
import torch
from PIL import Image

from adads import AdaDS

p = argparse.ArgumentParser()
p.add_argument("--image", required=True, help="RGB image")
p.add_argument("--depth", required=True, help="depth prompt: .npy in meters, or a 16-bit PNG")
p.add_argument("--depth_scale", type=float, default=1000.0, help="PNG value per meter (default: millimeters)")
p.add_argument("--output", default="output.npy", help="output depth in meters (.npy)")
p.add_argument("--weights", default="checkpoints/adads.safetensors")
args = p.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
model = AdaDS.from_pretrained(args.weights).to(device)

rgb = torch.from_numpy(np.array(Image.open(args.image).convert("RGB"), dtype=np.float32)).permute(2, 0, 1) / 127.5 - 1
if args.depth.endswith(".npy"):
    depth = np.load(args.depth).astype(np.float32)
else:
    depth = np.array(Image.open(args.depth), dtype=np.float32) / args.depth_scale
depth = torch.from_numpy(depth)[None, None]

pred = model(rgb[None].to(device), depth.to(device))[0, 0].cpu().numpy()
np.save(args.output, pred)
print(f"Saved {pred.shape[1]}x{pred.shape[0]} depth ({pred.min():.2f}-{pred.max():.2f} m) to {args.output}")
