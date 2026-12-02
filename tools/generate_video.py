import glob
import os
import re

import cv2
import numpy as np
from tqdm import tqdm

SAMPLES_DIR: str = 'default/samples_ddpm'
OUT_PATH: str = 'diffusion.mp4'
FPS: int = 30
STRIDE: int = 4
HOLD_FRAMES: int = 60
SCALE: int = 4


def read_frame(path: str, width: int, height: int) -> np.ndarray:
    img: np.ndarray | None = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f'could not read {path}')
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_NEAREST)


def main() -> None:
    paths: list[str] = glob.glob(os.path.join(SAMPLES_DIR, 'x0_*.png'))
    if not paths:
        raise SystemExit(f'no x0_*.png found in {SAMPLES_DIR}')

    paths.sort(key=lambda p: int(re.search(r'x0_(\d+)\.png$', p).group(1)), reverse=True)
    frames: list[str] = paths[::STRIDE]
    if frames[-1] != paths[-1]:
        frames.append(paths[-1])

    probe: np.ndarray | None = cv2.imread(frames[0], cv2.IMREAD_COLOR)
    if probe is None:
        raise SystemExit(f'could not read {frames[0]}')
    height, width = probe.shape[0] * SCALE, probe.shape[1] * SCALE
    width, height = width + width % 2, height + height % 2

    writer: cv2.VideoWriter = cv2.VideoWriter(
        OUT_PATH, cv2.VideoWriter.fourcc(*'mp4v'), FPS, (width, height))
    if not writer.isOpened():
        raise SystemExit('could not open VideoWriter')

    frame: np.ndarray = read_frame(frames[0], width, height)
    for path in tqdm(frames, desc='encoding'):
        frame = read_frame(path, width, height)
        writer.write(frame)

    for _ in range(HOLD_FRAMES):
        writer.write(frame)

    writer.release()
    print(f'{OUT_PATH}  -  {len(frames) + HOLD_FRAMES} frames @ {FPS} fps')


if __name__ == '__main__':
    main()