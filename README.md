## License Plate OCR Pipeline

This project detects license plates with [Ultralytics YOLO](https://docs.ultralytics.com) (YOLOv8/YOLO11) and reads the plate text using [EasyOCR](https://github.com/JaidedAI/EasyOCR). It works on still images, prerecorded videos, and live webcam streams while printing JSON summaries such as:

```json
{"frame_id": 7, "plate_text": "ABC1234", "confidence": 0.8731}
```

### Prerequisites
- Python 3.9 or newer
- Optional GPU support for EasyOCR (set `--cpu` to force CPU mode)
- For the OpenAI OCR workflow, set `OPENAI_API_KEY` or pass `--openai-api-key`
- A `.env` file with `OPENAI_API_KEY=...` is automatically loaded if present

### Install Dependencies
```bash
python -m venv .venv
.\.venv\Scripts\activate        # Windows (cmd/PowerShell)
# source .venv/bin/activate     # macOS/Linux
pip install --upgrade pip
pip install -r requirements.txt
```

### Usage
Replace `best.pt` with your YOLOv8/YOLO11 weights file. Press `q` to close video/webcam windows.

```bash
# Detect plates in a single image
python license_plate_ocr.py --model best.pt --media-type image --source path/to/image.jpg

# Process a prerecorded video
python license_plate_ocr.py --model best.pt --media-type video --source path/to/video.mp4

# Run on default webcam
python license_plate_ocr.py --model best.pt --media-type webcam

# Download and run Ultralytics ANPR demo assets (from https://github.com/ultralytics/notebooks)
python license_plate_ocr.py --demo-assets --media-type video --model demo --source demo

# Use OpenAI OCR instead of EasyOCR (set OPENAI_API_KEY first)
python license_plate_ocr.py --demo-assets --media-type video --model demo --source demo --ocr-backend openai --openai-model gpt-4o-mini
```

Additional flags:
- `--confidence 0.4` adjust YOLO confidence threshold (default 0.25).
- `--iou 0.5` custom IoU threshold for detections.
- `--cpu` force EasyOCR onto CPU if GPU drivers are unavailable.
- `--padding 15` expand crops before OCR (default 10 pixels, tuned from the reference Ultralytics ANPR notebook).
- `--output detections.mp4` save annotated frames (video/webcam) or annotated stills (image mode).
- `--demo-assets` downloads `anpr-demo-model.pt` and `anpr-demo-video.mp4` from the Ultralytics ANPR notebook to quickly reproduce their workflow.
- `--ocr-backend openai` switches to the OpenAI workflow from the Ultralytics notebook (`--openai-model`, `--openai-prompt`, and `--openai-api-key` customize it).
- `--hide-window` skip OpenCV preview windows (json output still prints).

### Notes
- Each detected plate is cropped, passed through EasyOCR, and drawn on the original frame.
- If no detections occur, the script keeps running and only prints output when plates are found.
- Errors (missing model, unreadable files) are caught and reported with descriptive messages.
