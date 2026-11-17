"""Lay out actual simulator renders for review, without altering geometry."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parent
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',21)
small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
canvas=Image.new('RGB',(1800,490),'white')
draw=ImageDraw.Draw(canvas)
items=[('folded_side','Folded: provisional 20 deg stop','Real stop needs thickness / axis-height check'),
       ('raised_side','Raised: arm 60 deg; tray folded','q_lower=40 deg, q_upper=0 deg'),
       ('open_side','Opened: task target','q_lower=40 deg, q_upper=70 deg')]
for i,(name,title,note) in enumerate(items):
    im=Image.open(ROOT/'generated'/f'preview_{name}.png').resize((600,400))
    canvas.paste(im,(600*i,75))
    draw.text((600*i+15,12),title,fill='#152e43',font=font)
    draw.text((600*i+15,43),note,fill='#526471',font=small)
canvas.save(ROOT/'generated/pose_sheet.png')
