"""Builds the data layout used by the scripts from a local clone of the public HAI dataset repository.

Inputs: a clone of https://github.com/icsdataset/hai with its Git LFS files downloaded (git lfs pull);
    data/manifest.json (file list and SHA-256 checksums).
Outputs: data/raw/, data/test/, data/raw_old/, data/repo/, data/heldout/ (symbolic links, or copies with --copy).
Paper: data preparation (HAI releases 20.07, 21.03, 22.04, 23.05).

Usage: python prepare_data.py /path/to/hai [--copy] [--verify]
The data folder is data/ in the repository, or the folder named by the environment variable HAI_DATA.
"""
import os, sys, json, shutil, hashlib, argparse
from paths import DATA, REPO

ap = argparse.ArgumentParser()
ap.add_argument('hai_clone', help='path to a clone of the HAI dataset repository (with LFS files)')
ap.add_argument('--copy', action='store_true', help='copy files instead of creating symbolic links')
ap.add_argument('--verify', action='store_true', help='check SHA-256 checksums against data/manifest.json')
a = ap.parse_args()
src_root = os.path.abspath(a.hai_clone)
manifest = json.load(open(os.path.join(str(REPO), 'data', 'manifest.json')))


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


bad = []
for dst, info in manifest.items():
    src = os.path.join(src_root, info['source'])
    out = os.path.join(DATA, dst)
    if not os.path.isfile(src):
        sys.exit(f'missing: {src}')
    if os.path.getsize(src) < 1024 and open(src, 'rb').read(40).startswith(b'version https://git-lfs'):
        sys.exit(f'{src} is a Git LFS pointer; run "git lfs pull" in the HAI clone first')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.lexists(out):
        os.remove(out)
    if a.copy:
        shutil.copy2(src, out)
    else:
        os.symlink(src, out)
    if a.verify and sha256(out) != info['sha256']:
        bad.append(dst)
print(f'{len(manifest)} files placed under {DATA}')
if a.verify:
    print('checksums: all match' if not bad else 'checksum mismatch: ' + ', '.join(bad))
    sys.exit(1 if bad else 0)
