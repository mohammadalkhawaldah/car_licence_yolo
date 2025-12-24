"""
License Plate OCR pipeline using YOLO (v8/v11) for detection and EasyOCR or OpenAI OCR for text recognition.

Features:
1. Detects license plates in images, videos, or webcam streams.
2. Crops detected plates and performs OCR to read text.
3. Overlays results on frames and prints JSON lines: {"frame_id": N, "plate_text": "...", "confidence": 0.00}.

Usage examples are provided at the bottom of this file.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.utils.downloads import safe_download
from ultralytics.utils.plotting import Annotator, colors

try:
    import easyocr  # type: ignore
except ImportError:
    easyocr = None

DEMO_MODEL_URL = (
    "https://github.com/ultralytics/assets/releases/download/v0.0.0/anpr-demo-model.pt"
)
DEMO_VIDEO_URL = (
    "https://github.com/ultralytics/assets/releases/download/v0.0.0/anpr-demo-video.mp4"
)


def load_env_file(env_path: str = ".env") -> None:
    """Load environment variables from a simple KEY=VALUE .env file."""
    path = Path(env_path)
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("\"'")
        if key and value and key not in os.environ:
            os.environ[key] = value


def download_if_missing(url: str, destination: Optional[str] = None) -> str:
    """Download a file from URL if it does not already exist."""
    target = Path(destination) if destination else Path(url.split("/")[-1])
    target.parent.mkdir(parents=True, exist_ok=True)

    if not target.exists():
        safe_download(
            url=url,
            file=target.name,
            dir=str(target.parent),
            unzip=False,
            exist_ok=True,
        )

    return str(target)


def _is_demo_placeholder(value: Optional[str]) -> bool:
    """Return True when CLI args request the Ultralytics demo assets."""
    if value is None:
        return True
    cleaned = value.strip().lower()
    return cleaned in {"", "demo", "anpr-demo"}


def resolve_inputs(args: argparse.Namespace) -> Tuple[str, str]:
    """Resolve model/source paths, optionally downloading Ultralytics demo assets."""
    model_path = args.model.strip() if args.model else ""
    source_path = args.source.strip() if args.source else ""

    if args.demo_assets:
        if _is_demo_placeholder(model_path):
            model_path = download_if_missing(DEMO_MODEL_URL)
        elif not Path(model_path).exists():
            model_path = download_if_missing(DEMO_MODEL_URL, destination=model_path)

        if args.media_type == "video" and _is_demo_placeholder(source_path):
            source_path = download_if_missing(DEMO_VIDEO_URL)

    if not model_path:
        raise ValueError(
            "Missing --model path. Provide weights or pass --demo-assets to fetch the Ultralytics demo model."
        )

    if args.media_type in {"image", "video"} and not source_path:
        raise ValueError(
            "--source path is required for image/video modes. Use --demo-assets for the Ultralytics sample video."
        )

    return model_path, source_path

@dataclass
class PlateDetection:
    """Container that holds a detection and OCR outcome for serialization."""

    frame_id: int
    plate_text: str
    confidence: float
    bbox: Tuple[int, int, int, int]

    def to_json(self) -> str:
        return json.dumps(
            {
                "frame_id": self.frame_id,
                "plate_text": self.plate_text,
                "confidence": round(self.confidence, 4),
            }
        )


class LicensePlateRecognizer:
    """Encapsulates YOLO detection and EasyOCR reading."""

    def __init__(
        self,
        model_path: str,
        languages: Optional[List[str]] = None,
        detection_conf: float = 0.25,
        iou: float = 0.45,
        use_gpu: bool = True,
        padding: int = 0,
        ocr_backend: str = "easyocr",
        openai_model: str = "gpt-4o-mini",
        openai_api_key: Optional[str] = None,
        openai_prompt: Optional[str] = None,
    ) -> None:
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model path does not exist: {model_path}")

        self.model = YOLO(model_path)
        self.ocr_backend = ocr_backend
        self.reader = None
        self.openai_client = None
        self.openai_model = openai_model
        self.openai_prompt = openai_prompt or (
            "Can you extract the vehicle number plate text inside the image?\n"
            "If you are not able to extract text, please respond with None.\n"
            "Only output the plate text. Replace non-English characters with a dot (.)."
        )

        if self.ocr_backend == "easyocr":
            if easyocr is None:
                raise RuntimeError(
                    "EasyOCR is not installed. Install easyocr or switch to --ocr-backend openai."
                )
            self.reader = easyocr.Reader(languages or ["en"], gpu=use_gpu)
        elif self.ocr_backend == "openai":
            from openai import OpenAI

            api_key = openai_api_key or os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "OpenAI API key not found. Set OPENAI_API_KEY env var or pass --openai-api-key."
                )
            self.openai_client = OpenAI(api_key=api_key)
        else:
            raise ValueError("Unsupported OCR backend. Use 'easyocr' or 'openai'.")

        self.detection_conf = detection_conf
        self.iou = iou
        self.padding = max(0, padding)

    def process_frame(self, frame: np.ndarray, frame_id: int) -> List[PlateDetection]:
        """Detect plates in a frame, run OCR, and annotate frame."""
        if frame is None or frame.size == 0:
            raise ValueError("Received empty frame for processing.")

        results = self.model.predict(
            frame, conf=self.detection_conf, iou=self.iou, verbose=False
        )

        annotator = Annotator(frame, line_width=2)
        processed: List[PlateDetection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for box in boxes:
                conf = float(box.conf)
                if conf < self.detection_conf:
                    continue

                cls_id = int(box.cls.item()) if box.cls is not None else 0
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                padded_x1 = max(0, x1 - self.padding)
                padded_y1 = max(0, y1 - self.padding)
                padded_x2 = min(frame.shape[1], x2 + self.padding)
                padded_y2 = min(frame.shape[0], y2 + self.padding)

                crop = frame[padded_y1:padded_y2, padded_x1:padded_x2]
                if crop.size == 0:
                    continue

                text, text_conf = self._run_ocr(crop)
                if not text:
                    continue
                combined_conf = min(1.0, conf * text_conf) if text_conf > 0 else conf
                processed.append(
                    PlateDetection(
                        frame_id=frame_id,
                        plate_text=text,
                        confidence=combined_conf,
                        bbox=(x1, y1, x2, y2),
                    )
                )

                label = f"{text or 'PLATE'} ({combined_conf:.2f})"
                annotator.box_label(
                    [x1, y1, x2, y2],
                    label=label,
                    color=colors(cls_id, True),
                )

        return processed

    def _run_ocr(self, crop: np.ndarray) -> Tuple[str, float]:
        """Run OCR backend on cropped plate."""
        if self.ocr_backend == "easyocr":
            return self._run_easyocr(crop)
        return self._run_openai_ocr(crop)

    def _run_easyocr(self, crop: np.ndarray) -> Tuple[str, float]:
        try:
            assert self.reader is not None
            ocr_results = self.reader.readtext(crop)
        except Exception:
            return "", 0.0

        if not ocr_results:
            return "", 0.0

        best = max(ocr_results, key=lambda item: item[2])
        text = best[1].strip().upper()
        return text, float(best[2])

    def _run_openai_ocr(self, crop: np.ndarray) -> Tuple[str, float]:
        if self.openai_client is None:
            return "", 0.0
        success, buffer = cv2.imencode(".jpg", crop)
        if not success:
            return "", 0.0
        base64_image = base64.b64encode(buffer).decode("utf-8")
        try:
            response = self.openai_client.chat.completions.create(
                model=self.openai_model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": self.openai_prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_image}"
                                },
                            },
                        ],
                    }
                ],
            )
        except Exception:
            return "", 0.0

        if not response.choices:
            return "", 0.0
        text = (response.choices[0].message.content or "").strip()
        if not text or text.lower() == "none":
            return "", 0.0

        text = text.replace("\n", " ").strip().upper()
        return text, 1.0

def read_image(image_path: str) -> np.ndarray:
    if not Path(image_path).exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = cv2.imread(image_path)
    if image is None:
        raise RuntimeError(f"Failed to read image: {image_path}")
    return image


def display_frame(window_name: str, frame: np.ndarray) -> None:
    """Show frame when GUI support is available."""
    try:
        cv2.imshow(window_name, frame)
        cv2.waitKey(1)
    except cv2.error as exc:
        raise RuntimeError(
            "OpenCV GUI is not available in this environment. "
            "Reinstall opencv-python (not headless) or use --hide-window."
        ) from exc


def process_image(
    recognizer: LicensePlateRecognizer,
    image_path: str,
    show_window: bool,
    output_path: Optional[str] = None,
) -> None:
    frame = read_image(image_path)
    detections = recognizer.process_frame(frame, frame_id=0)
    for detection in detections:
        print(detection.to_json())

    if output_path:
        cv2.imwrite(output_path, frame)

    if show_window:
        display_frame("License Plate OCR - Image", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def process_stream(
    recognizer: LicensePlateRecognizer,
    source: str,
    is_webcam: bool = False,
    show_window: bool = True,
    output_path: Optional[str] = None,
) -> None:
    cap = cv2.VideoCapture(0 if is_webcam else source)
    if not cap.isOpened():
        raise RuntimeError(
            "Unable to open webcam." if is_webcam else f"Unable to open video: {source}"
        )

    frame_id = 0
    window_name = "License Plate OCR - Webcam" if is_webcam else "License Plate OCR - Video"
    writer: Optional[cv2.VideoWriter] = None
    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            if output_path and writer is None:
                height, width = frame.shape[:2]
                fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                writer = cv2.VideoWriter(
                    output_path,
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps if fps > 0 else 30.0,
                    (width, height),
                )

            detections = recognizer.process_frame(frame, frame_id=frame_id)
            for detection in detections:
                print(detection.to_json())

            if writer is not None:
                writer.write(frame)

            if show_window:
                display_frame(window_name, frame)
            frame_id += 1

            if show_window and cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show_window:
            cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect license plates with YOLO and read text with OCR."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="",
        help="Path to YOLOv8/YOLO11 model weights (.pt). Defaults to Ultralytics demo weights when --demo-assets is set.",
    )
    parser.add_argument(
        "--media-type",
        type=str,
        choices=["image", "video", "webcam"],
        required=True,
        help="Which media input to process.",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="",
        help="Path to image/video file. Not required for webcam inputs.",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.25,
        help="Minimum detection confidence threshold.",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="IoU threshold for YOLO predictions.",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU for EasyOCR (default uses GPU if available).",
    )
    parser.add_argument(
        "--hide-window",
        action="store_true",
        help="Process inputs without opening preview windows.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Optional path to save annotated image/video output.",
    )
    parser.add_argument(
        "--padding",
        type=int,
        default=10,
        help="Pixel padding to apply around detected boxes before OCR (default 10).",
    )
    parser.add_argument(
        "--demo-assets",
        action="store_true",
        help="Download and use Ultralytics ANPR demo assets when local files are missing.",
    )
    parser.add_argument(
        "--languages",
        nargs="+",
        default=None,
        help="EasyOCR language codes (default ['en']).",
    )
    parser.add_argument(
        "--ocr-backend",
        choices=["easyocr", "openai"],
        default="easyocr",
        help="Choose OCR system: EasyOCR (local) or OpenAI vision OCR.",
    )
    parser.add_argument(
        "--openai-model",
        type=str,
        default="gpt-4o-mini",
        help="OpenAI model name when --ocr-backend=openai.",
    )
    parser.add_argument(
        "--openai-api-key",
        type=str,
        default="",
        help="Optional OpenAI API key override (otherwise use OPENAI_API_KEY env).",
    )
    parser.add_argument(
        "--openai-prompt",
        type=str,
        default="",
        help="Custom prompt for OpenAI OCR backend.",
    )
    return parser.parse_args()


def main() -> None:
    load_env_file()
    args = parse_args()

    model_path, source_path = resolve_inputs(args)

    recognizer = LicensePlateRecognizer(
        model_path=model_path,
        languages=args.languages,
        detection_conf=args.confidence,
        iou=args.iou,
        use_gpu=not args.cpu,
        padding=args.padding,
        ocr_backend=args.ocr_backend,
        openai_model=args.openai_model,
        openai_api_key=args.openai_api_key or None,
        openai_prompt=args.openai_prompt or None,
    )

    try:
        if args.media_type == "image":
            process_image(
                recognizer,
                image_path=source_path,
                show_window=not args.hide_window,
                output_path=args.output or None,
            )
        elif args.media_type == "video":
            process_stream(
                recognizer,
                source=source_path,
                is_webcam=False,
                show_window=not args.hide_window,
                output_path=args.output or None,
            )
        elif args.media_type == "webcam":
            process_stream(
                recognizer,
                source="",
                is_webcam=True,
                show_window=not args.hide_window,
                output_path=args.output or None,
            )
        else:
            raise ValueError(f"Unsupported media_type: {args.media_type}")
    except KeyboardInterrupt:
        print("Interrupted by user. Exiting gracefully...", file=sys.stderr)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

    # Example invocations (run from shell):
    # 1) Image:  python license_plate_ocr.py --model best.pt --media-type image --source sample.jpg
    # 2) Video:  python license_plate_ocr.py --model best.pt --media-type video --source footage.mp4
    # 3) Webcam: python license_plate_ocr.py --model best.pt --media-type webcam
    # 4) Ultralytics demo assets: python license_plate_ocr.py --demo-assets --media-type video --model demo --source demo
