"""
Instagram Reel/Post Visual Extraction Microservice
---------------------------------------------------
Two endpoints consumed by the n8n workflow's fallback (OCR) path:

  POST /api/process-video  {video_url, reel_id}
    -> download reel -> scene-detect keyframes -> dedupe -> OCR only
       frames that actually contain text -> return cleaned text.

  POST /api/ocr-image      {image_url}
    -> OCR a single Instagram Post image.

Design goals: cheap and fast. We never OCR every frame - only one
representative frame per detected scene, after removing near-duplicates.
"""

import os
import re
import tempfile
import shutil
import logging
from pathlib import Path
from typing import List

import cv2
import imagehash
import numpy as np
import requests
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from PIL import Image
from scenedetect import open_video, SceneManager
from scenedetect.detectors import ContentDetector
from paddleocr import PaddleOCR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("media-processor")

# --------------------------------------------------------------------------
# Config (override via environment variables)
# --------------------------------------------------------------------------
API_KEY = os.environ.get("MEDIA_PROCESSOR_API_KEY", "")  # set this in prod
MAX_KEYFRAMES = int(os.environ.get("MAX_KEYFRAMES", 20))
SCENE_THRESHOLD = float(os.environ.get("SCENE_THRESHOLD", 27.0))  # PySceneDetect ContentDetector default
PHASH_DEDUP_DISTANCE = int(os.environ.get("PHASH_DEDUP_DISTANCE", 6))  # lower = stricter dedup
MIN_WORDS_FOR_MEANINGFUL = int(os.environ.get("MIN_WORDS_FOR_MEANINGFUL", 5))
OCR_CONFIDENCE_THRESHOLD = float(os.environ.get("OCR_CONFIDENCE_THRESHOLD", 0.6))
DOWNLOAD_TIMEOUT = int(os.environ.get("DOWNLOAD_TIMEOUT", 60))

app = FastAPI(title="IG Media Processor")

# PaddleOCR model is loaded once at startup and reused across requests.
# use_angle_cls helps with rotated slide/whiteboard text; lang='en' can be
# changed or you can run multiple PaddleOCR instances per language.
_ocr_engine = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)


class ProcessVideoRequest(BaseModel):
    video_url: str
    reel_id: str | None = None


class OcrImageRequest(BaseModel):
    image_url: str


def _check_auth(x_api_key: str | None):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header")


def _download(url: str, dest: Path):
    with requests.get(url, stream=True, timeout=DOWNLOAD_TIMEOUT) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            shutil.copyfileobj(r.raw, f)


def _extract_scene_keyframes(video_path: Path, out_dir: Path) -> List[Path]:
    """Detect scene changes and grab ONE representative frame per scene,
    instead of sampling every frame. This is the main cost-saver."""
    video = open_video(str(video_path))
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector(threshold=SCENE_THRESHOLD))
    scene_manager.detect_scenes(video)
    scene_list = scene_manager.get_scene_list()

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_paths = []

    if not scene_list:
        # No scene cuts detected (short/static reel) - just grab a few evenly
        # spaced frames instead of every frame.
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        sample_count = min(6, max(1, total_frames))
        indices = np.linspace(0, max(total_frames - 1, 0), sample_count, dtype=int)
        for i, idx in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if ok:
                p = out_dir / f"frame_{i:03d}.jpg"
                cv2.imwrite(str(p), frame)
                frame_paths.append(p)
    else:
        for i, (start, end) in enumerate(scene_list[:MAX_KEYFRAMES]):
            mid_frame_num = int((start.get_frames() + end.get_frames()) / 2)
            cap.set(cv2.CAP_PROP_POS_FRAMES, mid_frame_num)
            ok, frame = cap.read()
            if ok:
                p = out_dir / f"frame_{i:03d}.jpg"
                cv2.imwrite(str(p), frame)
                frame_paths.append(p)

    cap.release()
    return frame_paths[:MAX_KEYFRAMES]


def _dedupe_frames(frame_paths: List[Path]) -> List[Path]:
    """Drop near-duplicate frames using perceptual hashing (OpenCV/Pillow)."""
    kept = []
    kept_hashes = []
    for p in frame_paths:
        try:
            h = imagehash.phash(Image.open(p))
        except Exception:
            continue
        is_dupe = any((h - kh) <= PHASH_DEDUP_DISTANCE for kh in kept_hashes)
        if not is_dupe:
            kept.append(p)
            kept_hashes.append(h)
    return kept


def _clean_text_lines(lines: List[str]) -> str:
    """Strip Instagram UI chrome and collapse duplicate lines across frames."""
    cleaned = []
    seen = set()
    for line in lines:
        t = line.strip()
        t = re.sub(r"@[\w.]+", "", t)
        t = re.sub(r"\b\d{1,2}:\d{2}(:\d{2})?\b", "", t)
        t = re.sub(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]", "", t)
        t = re.sub(r"\b(like|share|follow|comment|view profile|instagram)\b", "", t, flags=re.I)
        t = t.strip()
        if len(t) <= 1:
            continue
        key = t.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(t)
    return "\n".join(cleaned)


def _ocr_frame(path: Path) -> List[str]:
    """Run OCR on a single frame; return recognized text lines above the
    confidence threshold. Frames with no detected text boxes cost almost
    nothing since PaddleOCR's detector short-circuits quickly on blank/plain
    frames."""
    result = _ocr_engine.ocr(str(path), cls=True)
    lines = []
    if not result or not result[0]:
        return lines
    for line in result[0]:
        text, confidence = line[1][0], line[1][1]
        if confidence >= OCR_CONFIDENCE_THRESHOLD:
            lines.append(text)
    return lines


@app.post("/api/process-video")
def process_video(req: ProcessVideoRequest, x_api_key: str | None = Header(default=None)):
    _check_auth(x_api_key)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        video_path = tmp_path / "input.mp4"
        try:
            _download(req.video_url, video_path)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Could not download video: {e}")

        try:
            raw_frames = _extract_scene_keyframes(video_path, tmp_path)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Scene detection failed: {e}")

        deduped_frames = _dedupe_frames(raw_frames)

        all_lines = []
        frames_with_text = 0
        for frame_path in deduped_frames:
            lines = _ocr_frame(frame_path)
            if lines:
                frames_with_text += 1
                all_lines.extend(lines)

        cleaned_text = _clean_text_lines(all_lines)
        word_count = len(cleaned_text.split())
        has_meaningful_text = word_count >= MIN_WORDS_FOR_MEANINGFUL

        return {
            "reel_id": req.reel_id,
            "ocr_text": cleaned_text,
            "has_meaningful_text": has_meaningful_text,
            "frame_count": len(raw_frames),
            "deduped_frame_count": len(deduped_frames),
            "frames_with_text": frames_with_text,
            "keyframe_urls": [],  # extend: upload deduped_frames to S3/R2 and return URLs here
        }


@app.post("/api/ocr-image")
def ocr_image(req: OcrImageRequest, x_api_key: str | None = Header(default=None)):
    _check_auth(x_api_key)

    with tempfile.TemporaryDirectory() as tmp:
        image_path = Path(tmp) / "input.jpg"
        try:
            _download(req.image_url, image_path)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Could not download image: {e}")

        try:
            lines = _ocr_frame(image_path)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"OCR failed: {e}")

        cleaned_text = _clean_text_lines(lines)
        word_count = len(cleaned_text.split())
        has_meaningful_text = word_count >= MIN_WORDS_FOR_MEANINGFUL

        return {
            "ocr_text": cleaned_text,
            "has_meaningful_text": has_meaningful_text,
        }


@app.get("/health")
def health():
    return {"status": "ok"}
