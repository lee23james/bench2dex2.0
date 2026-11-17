"""Fail-fast SAM3.1 weight availability check; never substitute SAM3 silently."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from huggingface_hub import get_token,hf_hub_download,hf_hub_url,get_hf_file_metadata
from omnihoi_recon.common import save_json,sha256

REPO='facebook/sam3.1'
REVISION='daa63191845a41281374e725f4c9e51c7a824460'
FILENAME='sam3.1_multiplex.pt'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--download',action='store_true')
    p.add_argument('--run',default='adaptive_contact_v2_sam3_control')
    a=p.parse_args()
    result={'repo':REPO,'revision':REVISION,'filename':FILENAME,
            'local_HF_credentials_available':bool(get_token()),'SAM3_1_inference_executed':False,
            'minimum_runtime':'Python >=3.12; Torch >=2.7; latest official sam3 source',
            'fallback_used':False}
    checkpoint=a.checkpoint or ROOT/'weights/sam3.1'/FILENAME
    if checkpoint.is_file() and checkpoint.stat().st_size>0:
        result.update(status='local_weight_available_not_yet_inferred',path=str(checkpoint),sha256=sha256(checkpoint),
                      note='User-provided checkpoint identity needs verification against official metadata')
    else:
        try:
            metadata=get_hf_file_metadata(hf_hub_url(REPO,FILENAME,revision=REVISION),token=get_token())
            result.update(status='authorized_remote_weight_available_not_yet_inferred',size=metadata.size,commit_hash=metadata.commit_hash)
            if a.download:
                path=hf_hub_download(REPO,FILENAME,revision=REVISION,local_dir=ROOT/'weights/sam3.1')
                result.update(status='downloaded_not_yet_inferred',path=path,sha256=sha256(path))
        except Exception as exc:
            response=getattr(exc,'response',None)
            code=getattr(response,'status_code',None)
            result.update(status='blocked_weights_unavailable',http_status=code,error_type=type(exc).__name__,
                action='Obtain official model access, then log in locally with hf auth login; do not send tokens in chat. Or pass --checkpoint /path/to/sam3.1_multiplex.pt.')
    save_json(ROOT/'runs'/a.run/'sam31_access.json',result)
    print(result)
    return 3 if result['status']=='blocked_weights_unavailable' else 0

if __name__=='__main__':sys.exit(main())
