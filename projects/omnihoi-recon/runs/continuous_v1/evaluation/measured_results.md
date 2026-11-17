# Same 245-frame diagnostics (not 3D accuracy)

| Variant | Hand IoU↑ | Object IoU↑ | Sample penetration median/worst mm↓ | >1mm handframes | Penetrating area mm²↓ | Closest fingertip gap mm | Pixel motion px |
|---|---:|---:|---:|---:|---:|---:|---:|
| legacy | 0.840 | 0.737 | 0.00/0.40 | 0 | 0.0 | 2.65 | 52.4 |
| selected | 0.657 | 0.704 | 0.00/6.86 | 164 | 0.0 | 9.08 | 23.6 |
| raw | 0.670 | 0.660 | 3.50/8.33 | 282 | 330.3 | 1.54 | 0.0 |
| trusted | 0.665 | 0.661 | 3.06/8.47 | 266 | 176.7 | 1.54 | 1.1 |
| refined_trusted | 0.665 | 0.662 | 0.00/8.47 | 197 | 0.0 | 5.16 | 2.4 |

Entries are medians over 490 hand-frames, except explicit worst/count columns and object IoU over 245 frames. No claim of collision-free reconstruction.
