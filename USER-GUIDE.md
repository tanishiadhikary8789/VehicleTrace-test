# VehicleTrace AI · User Guide

VehicleTrace AI is a hackathon PoC for locating a vehicle in campus CCTV when its license plate is unreadable. It analyzes vehicle appearance, camera/zone, and time, then shows the track and supporting crop for a person to review.

## Start the PoC

1. Install Python 3.11 and follow the setup commands in `README.md`.
2. Start the API with `uvicorn api.main:app --host 127.0.0.1 --port 8010` (or run `powershell -ExecutionPolicy Bypass -File .\scripts\start-api.ps1`).
3. Run `./scripts/prepare-netlify.ps1`, then serve the interface with `python -m http.server 5500 --directory netlify-site`.
4. Open `http://localhost:5500`. The API status at the top should say **Inference API connected**.

Install Python packages first with `python -m pip install -r requirements.txt`. The first analysis downloads the YOLO model weights. Keep the API window open while using the web page.

## Live camera

1. Enter a camera or zone label such as **North Gate**.
2. Choose **Start live camera** and allow browser camera access.
3. Vehicle boxes appear over the preview. Track cards list the temporary ID, class, colour estimate, first and last seen time, frame count, and evidence crop.
4. Choose **Stop** to turn off the camera and close the tracking session.

The page sends resized camera frames to the API only while the live session is running. The API keeps one live session at a time. On a Netlify-hosted page, set the API address to a separately hosted HTTPS API; Netlify serves only the static web interface. A phone's `127.0.0.1` is the phone itself, not the computer running the API.

## Stored clip

Enter the camera/zone label. If you know it, set the clip's start time so results show wall-clock times; otherwise the results show clip-relative time. Select a short supported video and choose **Analyze clip**. The result includes a playable annotated MP4 and a track card for each vehicle. Raw uploads are deleted after processing.

Supported types: MP4, MOV, AVI, MKV, WEBM, and M4V. The form sends the selected file to `POST /api/analyze`. The API returns clip-local track IDs, type, approximate colour, first/last seen time, number of frames, confidence, and evidence crops. Choose **Search sightings** below to filter the saved results by vehicle type, colour, camera/zone, or time. The API database must remain available for saved searches.

## Search

Choose a vehicle class or approximate colour, optionally add a camera label, and set **After (seconds in clip)** to narrow the time. Choose **Search sightings**. Results include the saved evidence crop and time information. Search data is stored in SQLite on the API machine, so the same API must be running for later searches.

## What the result means

- YOLO detects COCO vehicle classes: car, motorcycle, bus, and truck.
- ByteTrack links detections between frames inside one video or live session.
- The broad colour estimate is approximate and can be affected by lighting, shadows, occlusion, and background.
- Track IDs reset between clips and sessions; they do not identify a vehicle across cameras.
- The PoC does not read plates, identify people, or make enforcement decisions.
- Cross-camera re-identification and natural-language search are future work, not working features.

## Stored data

The API stores vehicle metadata and evidence crops in `api/vehicletrace.db`. Annotated output clips use the operating system's temporary folder; old output is removed during a later clip analysis. For remote hosting, set `CORS_ORIGINS` to the exact site origin and set a long random `API_ACCESS_TOKEN` in the host's secret settings; enter that same key in the page on each device. The optional key is not committed to source. Do not connect unapproved camera feeds.
