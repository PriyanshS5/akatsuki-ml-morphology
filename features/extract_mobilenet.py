import numpy as np, os
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array, load_img
from tqdm import tqdm

IMG_DIR = "Akatsuki_filtered"   # contains pngs (filtered copies)
OUT_DIR = "Akatsuki_filtered/embeddings_mobilenet"
os.makedirs(OUT_DIR, exist_ok=True)

IMG_SIZE=(160,160)
model = MobileNetV2(weights='imagenet', include_top=False, pooling='avg', input_shape=(IMG_SIZE[0],IMG_SIZE[1],3))

files = sorted([f for f in os.listdir(IMG_DIR) if f.lower().endswith('.png')])
feats = []
for f in tqdm(files):
    img = load_img(os.path.join(IMG_DIR,f), target_size=IMG_SIZE)
    arr = img_to_array(img)
    arr = preprocess_input(arr)
    arr = np.expand_dims(arr,0)
    v = model.predict(arr)
    feats.append(v.ravel())

feats = np.vstack(feats)
np.save(os.path.join(OUT_DIR,'embeddings_mobilenet.npy'), feats)
with open(os.path.join(OUT_DIR,'files.txt'),'w') as fh:
    fh.write("\n".join(files))

print("saved", feats.shape)
