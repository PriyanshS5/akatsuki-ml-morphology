import os, glob
import numpy as np
from astropy.io import fits
import cv2
from tqdm import tqdm

BASE_DIR = "." # your local folder
OUT_DIR = "./Akatsuki_png"
os.makedirs(OUT_DIR, exist_ok=True)

# Find all 365nm FITS files
fits_files = sorted(glob.glob(os.path.join(BASE_DIR, "**/*_365_*.fit"), recursive=True))
print("Found", len(fits_files), "FITS files")

def load_fits(path):
    data = fits.getdata(path)
    if data.ndim > 2:
        data = data[0]
    return data.astype(np.float32)

def normalize(img):
    p1, p99 = np.percentile(img, (1,99))
    img = np.clip(img, p1, p99)
    img = (img - p1) / (p99 - p1 + 1e-9)
    return (img * 255).astype(np.uint8)

for fpath in tqdm(fits_files):
    img = load_fits(fpath)
    img = normalize(img)
    img = cv2.resize(img, (224, 224))
    outname = os.path.basename(fpath).replace(".fit", ".png")
    cv2.imwrite(os.path.join(OUT_DIR, outname), img)

print("DONE. PNGs saved in Akatsuki_png/")
