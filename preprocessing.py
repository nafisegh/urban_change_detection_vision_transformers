import os, csv
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.enums import Resampling as Rsp
from pathlib import Path
from tqdm import tqdm


import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--root', type=str, required=True, help='raw data root')
parser.add_argument('--out', type=str, required=True, help='output root')
parser.add_argument('--pairs_csv', type=str, required=True, help='CSV: t1,t2,mask (mask optional)')
parser.add_argument('--patch_size', type=int, default=256)
parser.add_argument('--stride', type=int, default=128)
parser.add_argument('--train_frac', type=float, default=0.8)
parser.add_argument('--min_fg_ratio', type=float, default=0.02, help='min positive ratio to keep a patch when labels exist')
parser.add_argument('--pos_oversample', type=float, default=0.5, help='fraction of patches sampled from positive regions if labels exist')
parser.add_argument('--reflectance_scale', type=float, default=None, help='e.g., 10000 for Sentinel-2 L2A; None to skip')

args = parser.parse_args()

ROOT = Path(args.root)
OUT  = Path(args.out)


BANDS=[1,2,3]

 

def read_raster(path):

   ds = rasterio.open(path)
   arr = ds.read()
   return ds,arr


def load_mask(mask_path, ref_ds):

    mask_path = Path(mask_path)
    if not mask_path.exists():
       return None
    if mask_path.suffix.lower() in ['.png', '.tif','.tiff']:
        with rasterio.open(mask_path) as mask:
             arr = mask.read()
             y = (arr[0] > 0).astype('uint8') 
             return y 


def scale_reflectance(x):

    if args.reflectance_scale and args.reflectance_scale > 0:
       x = x.astype('float32') / float(args.reflectance_scale)
       x =  np.clip(x,0,1).astype('float32')
    return x

def min_max_normalize(x):

    if np.min(x) != np.max(x):

       return (x-np.min(x))/(np.min(x)-np.max(x))
    else:
       return np.zeros((x.shape))

def stack_channels(t1,t2):

    t1_rgb = t1[np.array(BANDS)-1,:,:]
    t2_rgb = t2[np.array(BANDS)-1,:,:]
    x = np.concatenate([t1_rgb, t2_rgb], axis=0) 
    return x

def patchify(x,y, stride, patch, want_pos=False):

    C,H,W = x.shape
    ps = patch; st=stride
    patches = []
    for r in range(0,H-ps+1, st):
      for c in range(0,W-ps+1, st):
          xw = x[:, r:r+ps, c:c+ps]
          yw = y[r:r+ps, c:c+ps]
          if yw is not None and want_pos:
             if (yw.mean() < args.min_fg_ratio):
                continue
          if not np.isfinite(xw).any():
             continue
          patches.append((xw,yw))
    return patches

pairs = []

with open(args.pairs_csv, 'r') as f:

     reader = csv.reader(f)
     for row in reader:
         if len(row) == 0: continue
         t1, t2 = row[0].strip(), row[1].strip()
         mask = row[2].strip() if len(row) > 2 and row[2].strip() != '' else None
         pairs.append((t1,t2,mask)) 


all_patches = []

rng = np.random.default_rng(0)

pid = 0

for (t1_path, t2_path, mask_path) in tqdm(pairs, desc = 'Pairs'):

    ref_ds, t1 = read_raster(t1_path)
    _,t2 = read_raster(t2_path)

    #t1 = scale_reflectance(t1)
    t1 = min_max_normalize(t1)
    #t2 = scale_reflectance(t2)
    t2 = min_max_normalize(t2)

    y = load_mask(mask_path, ref_ds) if mask_path else None
    
    x = stack_channels(t1,t2)

    patches_pos = patchify(x,y, args.stride, args.patch_size, want_pos=True) if y is not None else []
    patched_all = patchify(x,y, args.stride, args.patch_size, want_pos=False)

    if y is not None and len(patched_all) > 0:

       n_total = len(patched_all)
       n_pos_target = int(args.pos_oversample * n_total)
       rng.shuffle(patches_pos)
       rng.shuffle(patched_all)	
       chosen = patches_pos[:n_pos_target] + patched_all

    else:
       	 
    	chosen = patches_all

    for (xw,yw) in chosen:

        save_to = OUT/ 'patches' / 'train'
        np.savez_compressed(save_to / f'p_{pid:08d}.npz', x=xw.transpose(1,2,0), y=(yw if yw is not None else np.zeros((args.patch_sizr, args.patch_size), dtype='uint8')))
        all_patches.append(str(save_to / f'p_{pid:08d}.npz'))
        pid +=1
 


  