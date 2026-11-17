import copy,json,sys
from pathlib import Path
ROOT=Path('/home/guagua/Bench2Dex/experiments/phone_stand_asset')
sys.path.insert(0,str(ROOT))
from build_asset import geometry,write_mjcf,write_usd
OUT=ROOT/'reviews/hook_direction_20261111/open_hook_reference'
OUT.mkdir(parents=True,exist_ok=True)
(OUT/'meshes').mkdir(exist_ok=True)
design=copy.deepcopy(json.loads((ROOT/'design.json').read_text()))
design['parameters']['fixed_hook_rotation_deg']=0
pieces,pivot=geometry(design)
names=[]
for part,solids in pieces.items():
 for i,s in enumerate(solids):
  name=f'{part}_{i}';names.append(name);s['mesh'].export(OUT/'meshes'/(name+'.stl'))
write_mjcf(OUT/'reference.xml',pieces,design,pivot,names)
write_usd(OUT/'phone_stand_open_hooks_outward.usda',pieces,design,pivot,'open')
(OUT/'reference_design.json').write_text(json.dumps(design,ensure_ascii=False,indent=2))
print('Built separate outward-hook geometry reference without modifying task asset.')
