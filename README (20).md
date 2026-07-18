# IG Media Processor

Small FastAPI microservice for the "visual fallback" branch of the n8n
Instagram workflow. Only runs when a Reel has no usable audio transcript,
or for OCR on Instagram Post images.

## What it does

- `POST /api/process-video` — downloads a reel, detects scene changes with
  PySceneDetect (one representative frame per scene, not every frame),
  drops near-duplicate frames with perceptual hashing, runs PaddleOCR on
  the survivors, strips Instagram UI noise/duplicate lines, and reports
  whether the result has enough real text to bother summarizing.
- `POST /api/ocr-image` — same OCR + cleanup, for a single Post image.
- `GET /health` — liveness check.

Both endpoints accept an optional `X-API-Key` header; set
`MEDIA_PROCESSOR_API_KEY` in the environment to require it.

## Run locally

```bash
pip install -r requirements.txt
uvicorn main:app --reload --port 8080
```

## Deploy (free-tier friendly)

**Fly.io**
```bash
fly launch --no-deploy   # creates fly.toml, pick a region
fly secrets set MEDIA_PROCESSOR_API_KEY=your-secret-key
fly deploy
```

**Railway**
```bash
railway init
railway up
# set MEDIA_PROCESSOR_API_KEY in the Railway dashboard's Variables tab
```

Either way you'll get a public HTTPS URL like
`https://ig-media-processor.fly.dev`.

## Wire it into the n8n workflow

In the workflow JSON, update these two HTTP Request nodes:

- **Process Video (Visual Extraction)**
  URL: `https://<your-deployed-domain>/api/process-video`
- **OCR Image (Post)**
  URL: `https://<your-deployed-domain>/api/ocr-image`

Add a header `X-API-Key: your-secret-key` to both HTTP Request nodes if you
set `MEDIA_PROCESSOR_API_KEY`.

## Notes / extension points

- `keyframe_urls` is returned empty in this reference version. To attach
  actual images to the Telegram message, upload the deduped frames to
  S3/Cloudflare R2/Supabase Storage inside `_extract_scene_keyframes` (or
  right after dedup) and return their public URLs.
- The first request after deploy will be slow — PaddleOCR downloads its
  detection/recognition models on first use. Consider a warmup request in
  your deploy pipeline, or bake the models into the Docker image.
- Tune `SCENE_THRESHOLD` (higher = fewer detected scenes = fewer frames =
  cheaper) and `MIN_WORDS_FOR_MEANINGFUL` (how much OCR text counts as
  "real content" vs. noise) via environment variables without touching code.
