"""Export three neutral, standalone human-HOI review videos and a share ZIP.

Crop the corresponding columns of rigid_comparison.mp4 and arrange source
overlay and fixed 3D side by side. No reconstruction or optimization is run.
"""
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import zipfile

import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/hoi_method_comparison/individual_videos'
SOURCE = OUT.parent / 'rigid_comparison.mp4'
VARIANTS = [
    ('01_native_hawor_mano', 'Native HaWoR / MANO', 'Native per-frame pose and shape'),
    ('02_current_fitted', 'Current fitted reconstruction', 'Current CAD-constrained hand fitting'),
    ('03_locked_fingers', 'Finger-pose-locked reconstruction', 'Original per-frame finger motion retained'),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    outputs = []
    with av.open(str(SOURCE)) as source:
        stream = source.streams.video[0]
        assert (stream.width, stream.height) == (1920, 844)
        fps = Fraction(stream.average_rate)
        assert fps == 30
        for stem, _, _ in VARIANTS:
            writer = av.open(str(OUT / f'{stem}.mp4'), 'w', options={'movflags': '+faststart'})
            video = writer.add_stream('libx264', rate=fps)
            video.width, video.height, video.pix_fmt = 1280, 422, 'yuv420p'
            video.thread_count = 4
            video.options = {'crf': '18', 'preset': 'fast'}
            outputs.append((writer, video))
        count = 0
        for k, frame in enumerate(source.decode(video=0)):
            pixels = frame.to_ndarray(format='bgr24')
            f = 80 + k
            for i, (stem, label, note) in enumerate(VARIANTS):
                left = pixels[:422, i*640:(i+1)*640].copy()
                right = pixels[422:, i*640:(i+1)*640].copy()
                for panel, title, subtitle in [
                    (left, f'{label} | source {f}', 'Source overlay | original 30 fps'),
                    (right, 'Fixed 3D view | human hands + stand', note),
                ]:
                    panel[:62] = 249
                    cv2.putText(panel, title, (14, 25), 0, .54, (35, 35, 35), 1, cv2.LINE_AA)
                    cv2.putText(panel, subtitle, (14, 48), 0, .43, (80, 80, 80), 1, cv2.LINE_AA)
                image = np.hstack([left, right])
                writer, video = outputs[i]
                for packet in video.encode(av.VideoFrame.from_ndarray(image, format='bgr24')):
                    writer.mux(packet)
                if f == 150:
                    cv2.imwrite(str(OUT / f'{stem}_preview.jpg'), image)
            count += 1
        assert count == 245, count
        for writer, video in outputs:
            for packet in video.encode():
                writer.mux(packet)
            writer.close()
    checks = {}
    for stem, _, _ in VARIANTS:
        path = OUT / f'{stem}.mp4'
        with av.open(str(path)) as file:
            rate = float(file.streams.video[0].average_rate)
            frames = list(file.decode(video=0))
            assert len(frames) == 245 and rate == 30
            assert all((frame.width, frame.height) == (1280, 422) for frame in frames)
        checks[path.name] = {'decoded_frames': 245, 'fps': rate, 'duration_s': 245/30,
                             'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    (OUT / 'README.txt').write_text('''HOI三版本独立视频

01_native_hawor_mano.mp4：原生HaWoR/独立MANO输出。
02_current_fitted.mp4：当前CAD约束下拟合后的人手。
03_locked_fingers.mp4：锁住每帧原生指关节，只优化整手旋转和平移的对照。
“锁指”不是手指不动：原视频中的逐帧手指运动仍保留，只是不允许优化器修改。

三份均为源帧80–324、245帧、30fps，约8.17秒。左侧为原片网格叠加，右侧为同一固定三维视角。
颜色：左手青色、右手蓝色、支架绿色。均为人手HOI重建，无机器人重定向。
可重点比较掌面朝向、遮挡指位、投影对应及手物接触。隐藏手指属于模型推断。

MANO/SMPL+H was used for character animation courtesy of the Max Planck Institute for Intelligent Systems.
''')
    (OUT / 'manifest.json').write_text(json.dumps({
        'source_comparison': str(SOURCE),
        'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'operation': 'crop existing rendered columns, rearrange overlay and 3D, replace review titles; no pose edits',
        'videos': checks,
    }, indent=2))
    archive = OUT.parent / 'HOI_three_versions_for_review.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as package:
        for stem, _, _ in VARIANTS:
            package.write(OUT / f'{stem}.mp4', f'{stem}.mp4')
        package.write(OUT / 'README.txt', 'README.txt')
    with zipfile.ZipFile(archive) as package:
        assert package.testzip() is None
    print(json.dumps({'videos': checks, 'zip': str(archive)}, indent=2))


if __name__ == '__main__':
    main()
