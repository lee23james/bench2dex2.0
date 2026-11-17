# Same 9-keyframe diagnostics (not 3D accuracy)

| Variant | Hand IoU↑ | Object IoU↑ | Sample penetration median/worst mm↓ | >1mm handframes | Penetrating area mm²↓ | Closest fingertip gap mm | Pixel motion px |
|---|---:|---:|---:|---:|---:|---:|---:|
| legacy | 0.840 | 0.754 | 0.00/0.00 | 0 | 0.0 | 2.15 | 54.5 |
| selected | 0.664 | 0.703 | 0.00/5.17 | 3 | 0.0 | 10.73 | 24.3 |
| raw | 0.691 | 0.672 | 1.20/7.90 | 10 | 66.7 | 3.85 | 0.0 |
| unweighted | 0.629 | 0.688 | 0.00/5.00 | 8 | 0.0 | 6.13 | 55.0 |
| dense | 0.603 | 0.687 | 1.46/7.08 | 9 | 62.4 | 4.64 | 57.1 |
| trusted | 0.690 | 0.673 | 0.26/7.97 | 8 | 6.3 | 6.19 | 1.1 |
| refined_dense | 0.544 | 0.684 | 0.00/0.68 | 0 | 0.0 | 7.11 | 69.3 |
| refined_trusted | 0.693 | 0.674 | 0.00/7.91 | 7 | 0.0 | 14.22 | 2.1 |

Entries are medians over 18 hand-keyframes, except explicit worst/count columns and object IoU over 9 frames. No claim of collision-free reconstruction.
