"""Build the portable Studio source bundle without local clips, caches or credentials."""
from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
NAME = 'VisualizeIT-Studio-V2'
FILES = (
    'README.md', 'Start_VisualizeIT_Studio.bat', 'docs/sample-card.png', 'docs/studio-v2.md',
    'bench/studio_ui.html',
    'bench/web/video/index.html', 'bench/web/video/video.css', 'bench/web/video/video.js',
    'scripts/map_video.py',
    *(f'bench/{module}.py' for module in (
        '__init__', 'bop_assets', 'cad_onboarding', 'camera_tracking', 'design_ai', 'design_generator',
        'fast_tracker', 'gpu_model_overlay', 'gpu_overlay', 'hand_control', 'hd_experiment', 'instant_target',
        'live_pipeline', 'mapping_candidates', 'model', 'motion_model', 'obj_model',
        'occlusion_mask', 'performance_experiment', 'pick_object', 'ply_model', 'recorded_cache',
        'object_shape', 'outline_shape', 'recorded_tracking', 'relocalizer', 'remote_zip', 'renderer', 'scan_mapping', 'shading', 'storage',
        'studio_server', 'test_gpu_overlay', 'test_instant_target', 'test_recorded_cache',
        'test_studio_server', 'tracker', 'video_experiment', 'video_map', 'video_studio', 'vision', 'ycb_assets',
    )),
    'scripts/run_studio_web.py', 'scripts/check_studio_camera.py', 'scripts/bench_camera_v2.py',
    'scripts/bench_recorded_tracking.py', 'scripts/bench_e2e_studio.py',
)


def build():
    buffer = BytesIO()
    with ZipFile(buffer, 'w') as archive:
        for rel in sorted(FILES):
            path = ROOT / rel
            if rel == 'README.md':
                intro, marker, _ = path.read_text(encoding='utf-8').partition('\n## Build the Studio ZIP')
                if not marker:
                    raise ValueError('Missing end of Studio setup instructions')
                data = intro.encode('utf-8')
            else:
                data = path.read_bytes()
            # Fixed timestamps make repeated builds from the same files comparable.
            archive.writestr(ZipInfo(f'{NAME}/{rel}'), data, compress_type=ZIP_DEFLATED)
    dest = ROOT / 'dist' / f'{NAME}.zip'
    dest.parent.mkdir(exist_ok=True)
    dest.write_bytes(buffer.getvalue())
    print(f'{dest} ({len(FILES)} files)\nSHA-256: {hashlib.sha256(buffer.getvalue()).hexdigest()}')


if __name__ == '__main__':
    build()
