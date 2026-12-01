# Campus Vision AI — merged PoC

This bundle joins the Campus Vision graphics dashboard and VehicleTrace AI in one site.

## Website options

- Open `site/index.html` and choose Campus Operations or VehicleTrace AI.
- Both workspaces include an “All workspaces” link back to the chooser.
- Publish only the `site/` folder as a static site on Netlify.

## VehicleTrace live inference

The browser interface is static; YOLO inference and ByteTrack run in the FastAPI service under `api/`. Install Python 3.11 and packages with `python -m pip install -r requirements.txt`, then run `uvicorn api.main:app --host 127.0.0.1 --port 8010` from this folder (or use `scripts/start-api.ps1`). Configure the API URL in VehicleTrace. For remote devices, host this API separately over HTTPS, set `CORS_ORIGINS` to the exact site origin, and set a private `API_ACCESS_TOKEN` in the host's secret settings. Enter that API URL and key in the page on each device. Netlify hosts only the static interface, not Python/PyTorch inference.

The Campus Operations dashboard is a simulation unless connected to a compatible WebSocket service. Do not present simulated values as live camera observations.

## Included source

- `site/` — Netlify-ready website pages and assets.
- `api/` — VehicleTrace Python API and tracker configuration.
- `requirements.txt`, `.env.example`, and `scripts/` — setup support.

No model weights, local database, environment secrets, or Python virtual environment are included.
