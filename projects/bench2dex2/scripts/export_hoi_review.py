"""Package a freshly rendered frozen human HOI sequence for visual review.

This changes titles and exports panel crops only; it never fits/edits poses.
Run render_hand_object_meshes.py on the frozen snapshot first.
"""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--directory', type=Path, default=ROOT / 'runs/hoi_reconstruction_review')
    a = p.parse_args()
    directory = a.directory.resolve()
    raw = directory / 'four_panel'
    report = json.loads((raw / 'report.json').read_text())
    ids = report['rendered_source_frame_indices']
    assert len(ids) == 245 and ids == list(range(80, 325))
    assert report['source_hands_sha256'] == '8e4b898970b4fc40daf1db322d7a787bcd0de9510d36304b6669583508647f4b'
    fps = Fraction(str(report['output_fps'])).limit_denominator(100000)
    writers = {}
    for name, height in [('hoi_review', 844), ('source_vs_overlay', 422), ('hoi_3d_views', 422)]:
        output = av.open(str(directory / f'{name}.mp4'), 'w', options={'movflags': '+faststart'})
        stream = output.add_stream('libx264', rate=fps)
        stream.width, stream.height, stream.pix_fmt = 1280, height, 'yuv420p'
        stream.options = {'crf': '18', 'preset': 'fast'}
        writers[name] = (output, stream)
    gallery = []
    selected = set(report['keyframes'])
    count = 0
    with av.open(str(raw / 'hand_object_meshes.mp4')) as source:
        for k, frame in enumerate(source.decode(video=0)):
            idx = ids[k]
            image = frame.to_ndarray(format='bgr24')
            assert image.shape == (844, 1280, 3)
            titles = [
                (0, 0, f'Source | frame {idx} | source time {idx/float(fps):.2f}s', 'Original RGB | original timing'),
                (640, 0, 'Human meshes projected into source', 'Frozen MANO + articulated CAD | fitted reconstruction'),
                (0, 422, 'Human HOI | fixed camera', 'Left: cyan | Right: blue | Stand: green'),
                (640, 422, 'Human HOI | fixed side view (-32 deg)', 'Hidden fingers inferred | no robot retargeting'),
            ]
            for x, y, title, subtitle in titles:
                image[y:y+62, x:x+640] = 249
                cv2.putText(image, title, (x+16, y+25), 0, .59, (36, 36, 36), 1, cv2.LINE_AA)
                cv2.putText(image, subtitle, (x+16, y+48), 0, .44, (88, 88, 88), 1, cv2.LINE_AA)
            for name, pixels in [('hoi_review', image), ('source_vs_overlay', image[:422]), ('hoi_3d_views', image[422:])]:
                output, stream = writers[name]
                for packet in stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(pixels), format='bgr24')):
                    output.mux(packet)
            if idx in selected:
                cv2.imwrite(str(directory / f'frame_{idx:06d}.jpg'), image)
                gallery.append(cv2.resize(image, (640, 422)))
            count += 1
    assert count == len(ids)
    for output, stream in writers.values():
        for packet in stream.encode():
            output.mux(packet)
        output.close()
    if len(gallery) % 2:
        gallery.append(np.full_like(gallery[0], 249))
    cv2.imwrite(str(directory / 'keyframes.jpg'), np.vstack([np.hstack(gallery[k:k+2]) for k in range(0, len(gallery), 2)]))
    writeup = {
        'status': 'human_hoi_review_requested_before_further_retargeting',
        'frames': count, 'source_frame_range': [80, 324], 'fps': float(fps),
        'duration_s': count / float(fps), 'pose_optimization_run': False,
        'new_reconstruction_inference_run': False, 'robot_retargeting_run': False,
        'hand_sha256': report['source_hands_sha256'], 'object_sha256': report['source_object_sha256'],
        'render_report': str(raw / 'report.json'), 'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'changes': 'New triangle-mesh render, concise review titles and panel exports; input poses unchanged.',
        'limits': ['Occluded fingers are model-inferred.', 'Existing CAD base is fixed, hooks nominal zero.',
                   'Low sampled penetration does not prove pose accuracy or measured contact.'],
    }
    (directory / 'review_manifest.json').write_text(json.dumps(writeup, indent=2))
    print(json.dumps(writeup, indent=2))


if __name__ == '__main__':
    main()
