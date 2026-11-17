"""Replay the six-photo Astra appearance request. Credentials stay in environment."""
import base64
import hashlib
import json
import os
from pathlib import Path
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent
MODEL = 'gpt-6-astra'
PHOTOS = ['upper_hinge_closeup.jpg', 'lower_hinge_closeup.jpg', 'rear_view.jpg',
          'front_view.jpg', 'side_view.jpg', 'folded_view.jpg']


def main():
    key = os.environ.get('OPENAI_API_KEY')
    if not key:
        raise SystemExit('Set OPENAI_API_KEY in the local process environment.')
    endpoint = os.environ.get('OPENAI_BASE_URL', 'https://api.openai.com/v1').rstrip('/')
    old = json.loads((ROOT/'design.json').read_text())
    content = [{'type':'input_text','text':(ROOT/'refinement_prompt.txt').read_text()}]
    hashes = {}
    for name in PHOTOS:
        path = ROOT/'reference/source_photos'/name
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        content.extend([{'type':'input_text','text':'SOURCE PHOTO '+name},
            {'type':'input_image','detail':'high','image_url':'data:image/jpeg;base64,'+
             base64.b64encode(path.read_bytes()).decode()}])
    previous = ROOT/'revisions/v1/generated/preview_open.png'
    content.extend([{'type':'input_text','text':'PREVIOUS GENERATED PREVIEW'},
        {'type':'input_image','detail':'high','image_url':'data:image/png;base64,'+
         base64.b64encode(previous.read_bytes()).decode()}])
    payload = {'model':MODEL,'reasoning':{'effort':'high'},'stream':True,
        'input':[{'role':'user','content':content}],'max_output_tokens':6000}
    request = urllib.request.Request(endpoint+'/responses',data=json.dumps(payload).encode(),
        headers={'Authorization':'Bearer '+key,'Content-Type':'application/json',
                 'Accept':'text/event-stream','User-Agent':'Mozilla/5.0'})
    completed = None
    try:
        with urllib.request.urlopen(request,timeout=300) as response:
            for line in response:
                line = line.decode().strip()
                if not line.startswith('data: ') or line[6:]=='[DONE]':
                    continue
                event=json.loads(line[6:])
                if event.get('type')=='response.completed':
                    completed=event['response']
                elif event.get('type') in ('error','response.failed'):
                    raise SystemExit('Provider returned a stream error; existing design preserved.')
    except urllib.error.HTTPError as error:
        raise SystemExit(f'Provider HTTP {error.code}; existing design preserved.') from None
    except urllib.error.URLError:
        raise SystemExit('Provider connection failed; existing design preserved.') from None
    if completed is None:
        raise SystemExit('No completed response; existing design preserved.')
    output=''.join(c.get('text','') for o in completed.get('output',[])
        for c in o.get('content',[]) if c.get('type')=='output_text').strip()
    fence=chr(96)*3
    if output.startswith(fence):
        output=output[output.find('\n')+1:output.rfind(fence)].strip()
    design=json.loads(output)
    for name in ['measured_m','mass_kg','joint_physics','poses_deg']:
        if design[name]!=old[name]:
            raise SystemExit(f'Protected field changed: {name}; existing design preserved.')
    if not set(old['parameters']).issubset(design['parameters']):
        raise SystemExit('Geometry parameters missing; existing design preserved.')
    out=ROOT/'generated'
    out.mkdir(exist_ok=True)
    (out/'astra_refinement_response.txt').write_text(output)
    (ROOT/'design.json').write_text(json.dumps(design,ensure_ascii=False,indent=2))
    record={'requested_model':MODEL,'returned_model':completed.get('model'),
        'response_id':completed.get('id'),'provider':endpoint,
        'source_images':['reference/source_photos/'+n for n in PHOTOS],
        'source_photo_sha256':hashes,
        'previous_preview_sha256':hashlib.sha256(previous.read_bytes()).hexdigest(),
        'usage':{k:v for k,v in completed.get('usage',{}).items() if k!='attribution'},
        'workflow':'Six-photo Astra appearance correction, then local deterministic geometry export',
        'physical_validation':'pending; rebuild and rerun both physics checks'}
    (ROOT/'refinement_record.json').write_text(json.dumps(record,indent=2))
    print('Saved corrected design. Rebuild assets and repeat validation before use.')

if __name__=='__main__':
    main()
