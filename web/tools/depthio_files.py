# Depth files in every format depthio.js reads (and PIZ, which it refuses), with the reference as ref.npy / ref_mm.npy.
#   python web/tools/depthio_files.py <empty dir>; then node web/tools/depthio_check.mjs <that dir>
import os, sys, numpy as np
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
import cv2, tifffile
out = sys.argv[1]
rng = np.random.default_rng(0)
H, W = 123, 217
yy, xx = np.mgrid[0:H, 0:W]
d = (1.5 + 0.01 * xx + 0.02 * yy + 0.05 * rng.standard_normal((H, W))).astype(np.float32)
d[10:20, 30:60] = 0; d[50, 50] = np.inf; d[60, 61] = np.nan
np.save(f'{out}/ref.npy', d)
ok = {}
def w(name, fn):
    try: fn(f'{out}/{name}'); ok[name] = True
    except Exception as e: print('skip', name, e)
for c, nm in [(0, 'none'), (1, 'rle'), (2, 'zips'), (3, 'zip')]:
    w(f'f32_{nm}.exr', lambda p: cv2.imwrite(p, d, [cv2.IMWRITE_EXR_TYPE, cv2.IMWRITE_EXR_TYPE_FLOAT, cv2.IMWRITE_EXR_COMPRESSION, c]))
    w(f'f16_{nm}.exr', lambda p: cv2.imwrite(p, d, [cv2.IMWRITE_EXR_TYPE, cv2.IMWRITE_EXR_TYPE_HALF, cv2.IMWRITE_EXR_COMPRESSION, c]))
w('piz.exr', lambda p: cv2.imwrite(p, d, [cv2.IMWRITE_EXR_COMPRESSION, 4]))
w('f32_none.tif', lambda p: tifffile.imwrite(p, d))
w('f32_be.tif', lambda p: tifffile.imwrite(p, d, byteorder='>'))
w('f32_deflate.tif', lambda p: tifffile.imwrite(p, d, compression='zlib'))
w('f32_deflate_fp.tif', lambda p: tifffile.imwrite(p, d, compression='zlib', predictor=3))
w('f32_lzw.tif', lambda p: tifffile.imwrite(p, d, compression='lzw'))
w('f32_tiled.tif', lambda p: tifffile.imwrite(p, d, tile=(32, 48), compression='zlib'))
w('f64_none.tif', lambda p: tifffile.imwrite(p, d.astype(np.float64)))
w('f32_cv2.tiff', lambda p: cv2.imwrite(p, d))
mm = np.where(np.isfinite(d), np.clip(d * 1000, 0, 65535), 0).astype(np.uint16)
np.save(f'{out}/ref_mm.npy', mm.astype(np.float32) / 1000)
w('u16.png', lambda p: cv2.imwrite(p, mm))
w('u16_rgb.png', lambda p: cv2.imwrite(p, np.dstack([mm, mm, mm])[..., ::-1].copy()))
w('u16_lzw_pred.tif', lambda p: tifffile.imwrite(p, mm, compression='lzw', predictor=2))
w('u16_packbits.tif', lambda p: tifffile.imwrite(p, mm, compression='packbits'))
w('u16.npy', lambda p: np.save(p, mm))
w('f32.npy', lambda p: np.save(p, d))
w('f64_be.npy', lambda p: np.save(p, d.astype('>f8')))
def pfm(p):
    with open(p, 'wb') as f:
        f.write(f'Pf\n{W} {H}\n-1.0\n'.encode()); f.write(np.flipud(d).astype('<f4').tobytes())
w('f32.pfm', pfm)
print(sorted(ok))
