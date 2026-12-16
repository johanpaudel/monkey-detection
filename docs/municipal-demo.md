# Run Pokhara Watch on Windows

Use only fictitious identities on a trusted development machine. Anyone who can reach the demo can use the simulated inbox, including the seeded administrator. Never forward this port, host it on a LAN, attach real cameras or point it at a real database. The detector CLI remains independent.

## Setup

Use 64-bit CPython 3.12 with pip and venv, Git, and Flutter stable 3.50.3 with Dart 3.14.3. Android testing also requires an Android SDK, platform tools, JDK 17 or the version required by Gradle, and an emulator or authorized USB device. The web build needs no Android SDK. Initial dependency downloads need internet.

In the current checkout, the isolated Python environment and Flutter SDK are already present. For a clean checkout use the following from the repository root in PowerShell. Replace the Python launcher with a full path to CPython if Windows resolves Python to MSYS2.

```powershell
git switch feature/municipal-app
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.lock
if (Test-Path .\.tools\flutter\bin) { $env:Path = "$PWD\.tools\flutter\bin;$env:Path" }
Push-Location mobile
flutter --version
flutter pub get --enforce-lockfile
flutter build web --no-web-resources-cdn
Pop-Location
```

## Start or restart

```powershell
$env:MUNICIPAL_MODE = 'demo'
.\.venv\Scripts\python.exe -m uvicorn backend.app:create_app --factory --host 127.0.0.1 --port 8000 --no-access-log --no-proxy-headers
```

The equivalent shortcut is `.\backend\demo.ps1`. Run one process without auto-reload. Startup applies the Alembic migration and seeds an empty database. Open [the app](http://127.0.0.1:8000/) in a current browser or [the API docs](http://127.0.0.1:8000/docs). The web build must exist before startup. Health at `/api/v1/health` should report demo, ready, simulated and recorder. Stop with Ctrl+C. SQLite state persists in ignored `municipal-demo.sqlite`. For a separate run set `$env:DEMO_DATABASE_URL = 'sqlite:///another-demo.sqlite'` before startup. Keep the previous database intact. No dotenv loader is used.

## Reproduce the access test

1. Use three windows side by side. Each window keeps its own in-memory session. Sign in as `municipal`, `asha` and `bimal` and confirm the simulated inbox. The codes are invented locally for each challenge. Register creates another resident with 3–32 lowercase letters, digits or underscores starting with a letter. Recover invalidates other sessions after simulated verification. Staff privileges come only from seeding.
2. On each resident screen enable **Settings → Simulated notifications** for this login. In **Access**, request **Lake Walk**. Open **Access** as municipal and approve both, choosing **No expiry**. Reject another request for **Hill Orchard** and verify no corresponding feed appears. Use a 30-second approval on a fresh request to test expiry. Rejected users can apply again.
3. Select **Cameras → Lake Walk → Start** in each resident window. Check the advancing UTC clock, moving pattern and black mask. Low data polls every 2.5 seconds. Backgrounding stops playback. Dashboard times are Nepal time. The second source has a distinct hillside pattern.
4. Wait up to 35 seconds for the next qualifying visit after approval. Each 30-second cycle includes noise, a group, a short gap and absence. See **Alerts**, open the recorded alert, copy its ID and flag feedback. Review it from the staff timeline. Test an authenticated web link by opening `http://127.0.0.1:8000/#visit/<id>` and signing in. Reopening the app requires login.
5. Restart both players. Revoke Asha in the staff **Access** tab while Bimal keeps watching. New requests for Asha should fail, old details disappear on refresh and the saved link becomes unavailable. Regranting only shows later visits. Simulate offline, unavailable, paused and recovery in the municipal **Cameras** tab. Disabling ends grants. Retirement is terminal for that camera. Use a new alias for a replacement.
6. Sign out using the toolbar. Signing back in retains grants and preferences. Re-enable the simulated device per login. No push provider or OS notification permission is used.

## Android debug

Keep the local server running. In a second PowerShell window run the following. For an emulator, the alias reaches the host's loopback. For a USB phone, reverse the port instead. Choose the device with `-d <device-id>` when there are multiple.

```powershell
if (Test-Path .\.tools\flutter\bin) { $env:Path = "$PWD\.tools\flutter\bin;$env:Path" }
Set-Location mobile
flutter doctor -v
flutter devices
flutter run --dart-define=API=http://10.0.2.2:8000
# For an authorized USB device instead
adb reverse tcp:8000 tcp:8000
flutter run
flutter test integration_test/demo_test.dart
adb reverse --remove tcp:8000
```

Run the integration test against an unmodified seed with English selected. For the emulator add the same `--dart-define` to the test command. Debug permits cleartext only for the two loopback destinations. No camera, microphone, contacts or location permission is required. Android app links, iOS packaging, platform credential storage and provider notifications remain separate work.

## Tests from the root

```powershell
$env:PYTHONPATH = 'src;.'
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m unittest discover -s tests/municipal -v
.\.venv\Scripts\python.exe tests/demo_http.py
if (Test-Path .\.tools\flutter\bin) { $env:Path = "$PWD\.tools\flutter\bin;$env:Path" }
Push-Location mobile
flutter analyze
flutter test
Pop-Location
```

The HTTP walkthrough launches Uvicorn on a temporary loopback port with a fresh database. It waits for an event without viewers, opens two sessions, measures the first denial after revocation and checks that the other feed advances. The optional PostgreSQL migration test is skipped unless `TEST_POSTGRES_URL` points at an isolated database named `municipal_ci`. CI creates this database with a random password.

## Optional Compose

Build the Flutter bundle first. Stop the native API. Use Docker Desktop with Linux containers and Compose v2. Generate a new secret once per local volume and store it in a local secret manager if the volume will be reused.

```powershell
$bytes = New-Object byte[] 32
[Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
$env:DEMO_DB_SECRET = [BitConverter]::ToString($bytes).Replace('-','')
docker compose -f infrastructure/compose.yaml up --build
# In the same shell after stopping
docker compose -f infrastructure/compose.yaml down
```

The database is private to Compose. Only the API publishes a loopback port. Keep the same secret on restart. Compose uses a separate volume from SQLite. Its bootstrap DB account is for the isolated demo only.

## Troubleshooting

- A 404 at the root means the web bundle is missing at startup. Build it and restart. A blank page warrants checking the browser's local WebAssembly support and network requests. The web renderer can request fallback fonts. Test Nepali glyph coverage offline on the target device.
- A 401 means sign in again. Staff tools require reauthentication after 15 minutes. All sessions expire after one hour. A 409 usually means the decision or grant already exists. A 429 means wait one minute. A 503 on playback means check the current camera state and worker.
- The API deliberately refuses every mode except explicit demo. No extra flag can enable a real pilot. If dependency setup fails, confirm the Python version and pip path, and use a clean virtual environment separate from YOLO.
- SQLite serializes transactions. For an unavailable camera test, switch its simulated state back to live and start a new session. The last visible frame cannot be recalled. Browser timers may pause when hidden.
