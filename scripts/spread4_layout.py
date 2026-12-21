"""Layout choice is independent of the spread4e push/reward stage."""
from pathlib import Path


ROOMS = {'original': 'lab_room_compact_spread4e', 'mixed': 'lab_room_compact_spread4e_mixed'}


def scene_dir(layout):
    return (Path(__file__).resolve().parents[1] / 'scenes' / ROOMS[layout]).resolve(strict=True)


def saved_layout(run_dir):
    """Use the saved scene name, never an absolute path from another machine."""
    import yaml
    params = Path(run_dir) / 'params/env.yaml' if run_dir else None
    if params and params.is_file():
        config = yaml.load(params.read_text(), Loader=yaml.BaseLoader) or {}
        name = Path(config.get('room_avoidance_scene_dir', '')).name
        if name == ROOMS['mixed']:
            return 'mixed'
    return 'original'
