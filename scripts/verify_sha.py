#!/usr/bin/env python3
"""verify_sha.py REPO LOCAL_DIR: every LFS file of the Hub repo must be in LOCAL_DIR with the SHA-256 the Hub lists."""
import hashlib, os, sys
from concurrent.futures import ProcessPoolExecutor
from huggingface_hub import HfApi
repo, d = sys.argv[1], sys.argv[2]
sib = [s for s in HfApi().model_info(repo, files_metadata=True).siblings if s.lfs]
def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()
with ProcessPoolExecutor(48) as ex:
    got = dict(zip([s.rfilename for s in sib], ex.map(sha, [os.path.join(d, s.rfilename) for s in sib])))
bad = [s.rfilename for s in sib if got[s.rfilename] != s.lfs.sha256]
print(f"SHA_CHECK {repo}: {len(sib) - len(bad)} of {len(sib)} LFS files match" + (f"; MISMATCH: {bad[:5]}" if bad else ""))
sys.exit(1 if bad else 0)
