# Run from repository root after installing backend/requirements.lock.
$ErrorActionPreference = "Stop"
$env:MUNICIPAL_MODE = "demo"
& .\.venv\Scripts\python.exe -m uvicorn backend.app:create_app --factory --host 127.0.0.1 --port 8000 --no-access-log --no-proxy-headers
exit $LASTEXITCODE
