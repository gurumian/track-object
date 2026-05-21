# Python Environment & Person Tracking (Ultralytics YOLO)

## Quick start (already installed)

```bash
cd /Users/sungmin/workspace/track-object
source .venv/bin/activate

yolo track model=yolo11s.pt source=1 classes=0 show=True tracker=botsort.yaml conf=0.25
```

- **`track`**: Assigns an ID to each person and follows them across frames
- **`classes=0`**: COCO class `person` only
- **`source=1`**: Real webcam on Mac (see [Mac camera notes](#4-mac-camera-notes) below)
- **`tracker=botsort.yaml`**: BoT-SORT (better at occlusion and re-identification)
- **`conf=0.25`**: Detection confidence (helps reduce broken track IDs)

Exit: focus the inference window and press `q` or `Esc`

---

## 1. Installation

### uv (recommended)

**uv** (by Astral, the team behind `ruff`) is the most popular modern Python tool. It handles venv, pip, and Python versions in one CLI.

```bash
brew install uv

cd /Users/sungmin/workspace/track-object
uv venv
source .venv/bin/activate

uv pip install ultralytics
uv pip install "lap>=0.5.12"   # required for track mode
```

> **Note:** A venv created with `uv venv` may not include `pip`. Use `uv pip install` for packages.  
> If you skip `lap`, Ultralytics may try to auto-install it and fail with `No module named pip`.

### Pin Python version (optional)

```bash
uv python install 3.12
uv venv --python 3.12
source .venv/bin/activate
uv pip install ultralytics "lap>=0.5.12"
```

### venv + pip (alternative)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install ultralytics "lap>=0.5.12"
```

### Verify installation

```bash
python -c "from ultralytics import YOLO; print('ok')"
yolo help
```

---

## 2. Run person tracking

### Recommended command (webcam)

```bash
source .venv/bin/activate

yolo track model=yolo11s.pt source=1 classes=0 show=True tracker=botsort.yaml conf=0.25
```

On first run, `yolo11s.pt` is downloaded automatically.

### Option reference

| Argument | Value | Description |
|----------|-------|-------------|
| `model` | `yolo11s.pt` | Small model — often better ID persistence than `yolo11n` |
| `source` | `1` | Webcam device index (on Mac, `1` is often the real camera) |
| `classes` | `0` | Person class only |
| `tracker` | `botsort.yaml` | BoT-SORT (default, prioritizes track quality) |
| `conf` | `0.25` | Confidence threshold |
| `show` | `True` | Show live preview |
| `save` | `True` | (optional) Save output under `runs/detect/track*` |

### Tracker comparison

```bash
# BoT-SORT — prioritize track quality (recommended)
yolo track model=yolo11s.pt source=1 classes=0 show=True tracker=botsort.yaml conf=0.25

# ByteTrack — faster; ID persistence may be weaker than BoT-SORT
yolo track model=yolo11s.pt source=1 classes=0 show=True tracker=bytetrack.yaml conf=0.25
```

### Test with a video file (no webcam)

```bash
yolo track model=yolo11s.pt source='https://youtu.be/LNwODJXcvt4' classes=0 show=True tracker=botsort.yaml conf=0.25
```

---

## 3. Use track IDs in Python

```python
from ultralytics import YOLO

model = YOLO("yolo11s.pt")

for result in model.track(
    source=1,
    classes=[0],
    stream=True,
    persist=True,
    tracker="botsort.yaml",
    conf=0.25,
    show=True,
):
    if result.boxes is None or result.boxes.id is None:
        continue

    boxes = result.boxes.xyxy.cpu().numpy()
    ids = result.boxes.id.int().cpu().tolist()

    for box, track_id in zip(boxes, ids):
        x1, y1, x2, y2 = box
        print(f"person id={track_id} box=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})")
```

- **`stream=True`**: Required for webcam/streams (saves memory)
- **`persist=True`**: Keep track IDs across frames

---

## 4. Mac camera notes

### Permissions

Enable camera access for your terminal app (Terminal, iTerm, **Cursor**, etc.) under  
**System Settings → Privacy & Security → Camera**.

Restart the terminal after changing permissions.

### `source=0` vs `source=1`

On Mac, `source=0` often **opens successfully but returns a black screen**. The real webcam is usually **`source=1`**.

```bash
# Find which index is the real camera (mean > 10 is normal)
python -c "
import cv2
for i in range(3):
    cap = cv2.VideoCapture(i)
    if not cap.isOpened():
        continue
    for _ in range(10):
        cap.read()
    ret, im = cap.read()
    print(i, 'mean=', round(im.mean(), 1) if ret else 'fail')
    cap.release()
"
```

### Troubleshooting

| Symptom | Cause / fix |
|---------|-------------|
| `not authorized to capture video` | macOS camera permission not granted |
| `Failed to open 0` | Permission issue or wrong device index |
| Black screen and `(no detections)` | Switch `source=0` → **`source=1`** |
| `not enough matching points` | Black/empty frames — check camera index |
| `No module named lap` | Run `uv pip install "lap>=0.5.12"` |

---

## 5. Virtual environment tools

| Tool | Role | When to use |
|------|------|-------------|
| **uv** | venv + pip + Python version + lockfile | Default for new projects |
| **venv** | Built-in virtual environment | Simple setups, no extra install |
| **Poetry** | Dependencies + packaging | Library/app publishing |
| **conda / pixi** | Scientific / non-Python binaries | CUDA and complex stacks |

---

## Links

- [uv docs](https://docs.astral.sh/uv/)
- [Ultralytics track mode](https://docs.ultralytics.com/modes/track/)
