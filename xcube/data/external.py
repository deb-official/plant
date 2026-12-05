
from __future__ import annotations
from fastdownload import FastDownload
from functools import lru_cache
from ..imports import *
import xcube.data

__all__ = ['xcube_cfg', 'xcube_path', 'XURLs', 'untar_xxx']

@lru_cache(maxsize=None)
def xcube_cfg() -> Config: # Config that contains default download paths for `data`, `model`, `storage` and `archive`
    "`Config` object for xcube's `config.ini`"
    return Config(Path(os.getenv('XCUBE_HOME', '~/.xcube')), 'config.ini', create=dict(
        data = 'data', archive = 'archive', storage = 'tmp', model = 'models'))

def xcube_path(folder:str) -> Path: 
    "Local path to `folder` in `Config`"
    return xcube_cfg().path(folder)

class XURLs():
    "Where each dataset comes from. `untar_xxx` returns its folder under ~/.xcube/data."
    LOCAL_PATH = Path.cwd()
    # Built or placed by hand; this code never downloads them. MIMIC-III and MIMIC-IV need credentialed PhysioNet
    # access and may not be redistributed (nor may anything derived from them): build them as in
    # docs/reproduce/mimic.md. EURLEX-4K and WIKI10-31K come from the Extreme Classification Repository:
    # docs/reproduce/xmtc.md. `untar_xxx` finds each one by its archive name, without extensions, under
    # ~/.xcube/data (XURLs.MIMIC4_DEMO -> ~/.xcube/data/mimic4_demo/), so keep these names.
    LOCAL = 'local://'
    MIMIC3 = f'{LOCAL}mimic3/mimic3.tgz'
    MIMIC3_DEMO = f'{LOCAL}mimic3/mimic3_demo.tgz'
    MIMIC3_L2R = f'{LOCAL}mimic3/mimic3_l2r/mimic3_l2r.tgz'
    MIMIC3_L2R_DEMO = f'{LOCAL}mimic3/mimic3_l2r/mimic3_l2r_demo.tgz'
    MIMIC4 = f'{LOCAL}mimic4/mimic4.tgz'
    MIMIC4_DEMO = f'{LOCAL}mimic4/mimic4_demo.tar.gz'
    MIMIC4_L2R = f'{LOCAL}mimic4/mimic4_l2r/mimic4_l2r.tgz'
    WIKI10_31K = f'{LOCAL}wiki10-31k/Wiki10-31K.tgz'
    EURLEX_4K = f'{LOCAL}eurlex-4k/Eurlex-4k.tgz'
    # Public, no data-use agreement: CodiEsp (CLEF eHealth 2020), ICD-10-coded clinical cases,
    # CC BY 4.0, doi:10.5281/zenodo.3837305 -- see scripts/create_codiesp.py
    CODIESP = 'https://zenodo.org/records/3837305/files/codiesp.zip?download=1'
    # Built locally by scripts/create_eurlex57k.py into ~/.xcube/data/eurlex57k (from the authors' Internet Archive
    # item EURLEX57K); untar_xxx returns that folder when it exists. No remote archive of this name is published.
    EURLEX57K = 'https://archive.org/download/EURLEX57K/eurlex57k.tgz'
    EURLEX57K_SMOKE = 'https://archive.org/download/EURLEX57K/eurlex57k_smoke.tgz'   # a small subset, same builder

    def path(
        url:str='.', # File to download
        c_key:str='archive' # Key in `Config` where to save URL
    ) -> Path:
        "Local path where to download based on `c_key`"
        fname = url.split('/')[-1]
        local_path = XURLs.LOCAL_PATH/('models' if c_key=='model' else 'data')/fname
        if local_path.exists(): return local_path
        return xcube_path(c_key)/fname


# Your own datasets: PLANT_DATASETS="NAME=folder[,NAME2=folder2]" adds XURLs.NAME for ~/.xcube/data/<folder>/ (built by
# hand, never downloaded). The stages name their output folder after NAME (`--source_url=XURLs.NAME`).
for _spec in filter(None, (x.strip() for x in os.environ.get('PLANT_DATASETS', '').split(','))):
    _name, _, _folder = _spec.partition('=')
    if not (_name.isidentifier() and _folder):
        raise ValueError(f"PLANT_DATASETS entry {_spec!r}: expected NAME=folder, NAME a Python identifier")
    setattr(XURLs, _name, f'{XURLs.LOCAL}{_folder}/{_folder}.tgz')

def untar_xxx(
    url:str, # File to download
    archive:Path=None, # Optional override for `Config`'s `archive` key
    data:Path=None, # Optional override for `Config`'s `data` key
    c_key:str='data', # Key in `Config` where to extract file
    force_download:bool=False, # Setting to `True` will overwrite any existing copy of data
    base:str='~/.xcube' # Directory containing config file and base of relative paths
) -> Path: # Path to extracted file(s)
    "Download `url` using `FastDownload.get`"
    d = FastDownload(xcube_cfg(), module=xcube.data, archive=archive, data=data, base=base)
    if url.startswith(XURLs.LOCAL):   # a dataset built by hand: return its folder, never try to download it
        # fastdownload resolves the folder name through the archive folder; without it, the name comes out wrong
        Path(archive or xcube_cfg().path('archive')).mkdir(parents=True, exist_ok=True)
        if force_download:
            raise ValueError(f"{url} is built locally, not downloaded; force_download does not apply")
        try:
            return d.get(url, extract_key=c_key)
        except Exception as e:
            name = url.split('/')[-1].split('.')[0]
            how = "docs/reproduce/mimic.md" if name.lower().startswith("mimic") else "docs/reproduce/xmtc.md"
            raise FileNotFoundError(f"{url}: no local folder ~/.xcube/data/{name}/ (or under $XCUBE_HOME). "
                                    f"This dataset is never downloaded; build it as described in {how}.") from e
    return d.get(url, force=force_download, extract_key=c_key)
