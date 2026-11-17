"""Lay out actual simulator renders for review, without altering geometry."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parent
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',21)
small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
canvas=Image.new('RGB',(1800,490),'white')
draw=ImageDraw.Draw(canvas)
items=[('folded_side','Folded: horizontal 0 deg','q = [0, 0, 0, 0] deg'),
       ('raised_side','Raised: arm 60 deg; tray folded','q = [60, 0, 0, 0] deg'),
       ('open_side','Opened: both hooks outward','q = [60, 70, 90, 90] deg')]
for i,(name,title,note) in enumerate(items):
    im=Image.open(ROOT/'generated'/f'preview_{name}.png').resize((600,400))
    canvas.paste(im,(600*i,75))
    draw.text((600*i+15,12),title,fill='#152e43',font=font)
    draw.text((600*i+15,43),note,fill='#526471',font=small)
canvas.save(ROOT/'generated/pose_sheet.png')
