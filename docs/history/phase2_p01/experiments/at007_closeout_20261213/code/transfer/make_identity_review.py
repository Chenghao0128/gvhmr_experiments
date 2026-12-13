"""Make review sheets from existing rendered 2D videos; no model inference."""
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
FRAMES = {
    '019_fcc23570': list(range(0, 600, 30)) + list(range(145, 166, 4)) +
        list(range(232, 306, 4)) + list(range(448, 510, 5)) + list(range(555, 600, 4)),
    '024_7f49118a': list(range(0, 600, 40)) + [4, 11, 287, 295, 303, 305, 312, 320, 327, 400, 410, 413, 425, 440, 599],
    '039_1f791160': list(range(0, 600, 60)) + [8, 9, 75, 83, 149, 165, 543, 550, 599],
}

def main():
    out = ROOT / 'identity_review'
    out.mkdir(exist_ok=True)
    for case, frames in FRAMES.items():
        capture = cv2.VideoCapture(str(ROOT / 'tracks' / case / 'tracked_full.mp4'))
        assert capture.isOpened(), case
        tiles = []
        for frame in sorted(set(frames)):
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, image = capture.read()
            assert ok, (case, frame)
            # Crop main action only in 019; include full frame in outdoor cases.
            if case.startswith('019'):
                image = image[15:710, 330:1180]
            tile = cv2.resize(image, (600, 360))
            cv2.rectangle(tile, (0, 0), (210, 26), (0, 0, 0), -1)
            cv2.putText(tile, f'{case[:3]} f{frame} t={frame/30:.3f}', (6, 19),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
            tiles.append(tile)
        capture.release()
        for page, start in enumerate(range(0, len(tiles), 8)):
            batch = tiles[start:start+8]
            batch += [np.zeros_like(tiles[0])] * (8-len(batch))
            sheet = np.vstack([np.hstack(batch[i:i+2]) for i in range(0,8,2)])
            ok, data = cv2.imencode('.jpg', sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
            assert ok
            (out / f'{case}_{page:02d}.jpg').write_bytes(data.tobytes())
        print('IDENTITY_SHEETS', case, len(tiles), flush=True)

if __name__ == '__main__':
    main()
