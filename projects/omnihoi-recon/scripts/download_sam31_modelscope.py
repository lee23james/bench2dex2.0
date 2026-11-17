"""Fetch the original-format SAM3.1 checkpoint from the public ModelScope mirror.

Pin the mirror revision and verify every downloaded byte against its file hash.
This prepares weights only; it does not run segmentation or alter old results.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from omnihoi_recon.common import save_json,sha256

REPO='facebook/sam3.1'
REVISION='616acbee0b9ed4177f1f389e3c13594a0a1f6398'
CHECKPOINT='sam3.1_multiplex.pt'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'weights/sam3.1')
    a=p.parse_args();out=a.output;out.mkdir(parents=True,exist_ok=True)
    api=f'https://modelscope.cn/api/v1/models/{REPO}/repo'
    with urlopen(api+'/files?'+urlencode({'Revision':REVISION,'Recursive':'true'}),timeout=60) as response:
        metadata=json.load(response)
    assert metadata['Success'],metadata
    files={r['Path']:r for r in metadata['Data']['Files'] if r['Type']=='blob'}
    checkpoint=files[CHECKPOINT]
    assert checkpoint['Size']==3502755717
    assert checkpoint['Sha256']=='0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6'
    save_json(out/'modelscope_repository.json',metadata)
    downloaded={}
    for name in ['LICENSE','README.md','config.json',CHECKPOINT]:
        record=files[name];path=out/name
        if path.exists():
            assert path.stat().st_size==record['Size'] and sha256(path)==record['Sha256'],f'Refuse to replace existing mismatched file: {path}'
        else:
            partial=path.with_suffix(path.suffix+'.partial')
            offset=partial.stat().st_size if partial.exists() else 0
            assert offset<=record['Size']
            print('Download/resume',name,'at',offset,'/',record['Size'],flush=True)
            if offset<record['Size']:
                headers={'User-Agent':'omnihoi-recon-sam31-download/1.0'}
                if offset:headers['Range']=f'bytes={offset}-'
                url=api+'?'+urlencode({'Revision':REVISION,'FilePath':name,'download':'true'})
                with urlopen(Request(url,headers=headers),timeout=180) as response:
                    if offset:
                        assert response.status==206 and response.headers.get('Content-Range','').startswith(f'bytes {offset}-')
                    else:
                        assert response.status==200,('Unexpected partial response',response.status,response.headers.get('Content-Range'))
                    with partial.open('ab' if offset else 'xb') as f:
                        total=offset;next_log=total+256*1024*1024;next_sync=total+64*1024*1024
                        while chunk:=response.read(4*1024*1024):
                            f.write(chunk);total+=len(chunk)
                            if total>=next_sync:
                                f.flush();os.fsync(f.fileno());next_sync=total+64*1024*1024
                            if total>=next_log:
                                print(name,total,'/',record['Size'],flush=True);next_log=total+256*1024*1024
                        f.flush();os.fsync(f.fileno())
            assert partial.stat().st_size==record['Size'],('Wrong download size',name,partial.stat().st_size)
            assert sha256(partial)==record['Sha256'],('Checksum mismatch; partial retained',name)
            partial.replace(path)
            fd=os.open(out,os.O_RDONLY|os.O_DIRECTORY)
            try:os.fsync(fd)
            finally:os.close(fd)
        downloaded[name]={'bytes':path.stat().st_size,'sha256':sha256(path)}
        print('Verified',name,downloaded[name],flush=True)
    # HF hides gated LFS hashes, but the public Git blob ID identifies the LFS
    # pointer, including its SHA-256 and size. Reconstruct it independently.
    pointer=f'version https://git-lfs.github.com/spec/v1\noid sha256:{checkpoint["Sha256"]}\nsize {checkpoint["Size"]}\n'.encode()
    blob_id=hashlib.sha1(f'blob {len(pointer)}\0'.encode()+pointer).hexdigest()
    hf_url='https://huggingface.co/api/models/facebook/sam3.1/tree/daa63191845a41281374e725f4c9e51c7a824460?recursive=true'
    with urlopen(hf_url,timeout=60) as response:tree=json.load(response)
    official=next(r for r in tree if r['path']==CHECKPOINT)
    assert blob_id==official['oid'],('Mirror checkpoint does not match official HF LFS pointer',blob_id,official['oid'])
    save_json(out/'download_provenance.json',{'status':'downloaded_and_hash_verified_not_yet_inferred',
        'repo':REPO,'provider':'ModelScope','revision':REVISION,'public_download_without_credentials':True,
        'files':downloaded,'official_HF_revision':'daa63191845a41281374e725f4c9e51c7a824460',
        'official_HF_pointer_blob_id':official['oid'],'reconstructed_pointer_blob_id':blob_id,
        'matches_official_checkpoint_pointer':True,'inference_executed':False,
        'license':'SAM License; retained alongside checkpoint; download availability does not waive its terms'})
    print('SAM3.1 original checkpoint downloaded and matched to official HF pointer:',out/CHECKPOINT,flush=True)


if __name__=='__main__':main()
