# Municipal system boundaries and field plan

[Setup and two-viewer walkthrough](municipal-demo.md) · [Existing CLI](../README.md) · [Dataset release](dataset.md)

## Architecture and decisions

```mermaid
flowchart LR
  Phone[Flutter app] -->|demo codes| ID[Local identity emulator]
  Phone -->|bearer and playback headers| API[FastAPI on loopback]
  API --> DB[(SQLite or private PostgreSQL)]
  API --> Frame[Latest masked JPEG in RAM]
  Worker[One simulation worker] --> Frame
  Pattern[Generated patterns] --> Worker
  Worker -->|observations and transactional jobs| DB
  DB --> Recorder[Local delivery recorder]
  Cam[Approved private camera] -. VPN .-> Relay[Private ingest and decoder]
  Relay -. fresh samples .-> Model[Verified YOLO worker]
  Model -. observations .-> DB
  Relay -. mandatory masks .-> Storage[Private evidence storage]
  Phone -. identity .-> Provider[Production IdP]
  Provider -. verified claims .-> Public[Future TLS public API]
  Public -. permissions .-> DB
  Public -. controlled access .-> Storage
  DB -. recheck before dispatch .-> Push[Future provider]
  Push -. generic message .-> Phone
```

Solid lines are the local demonstration. Dotted connections are planned. No public service, real relay, push, identity tenant, object store or VPN is provisioned. Only an explicit `MUNICIPAL_MODE=demo` starts the app. All other settings fail startup. The real deployment target is silent pilot with municipal reviewers only. Site viewing and alert flags default off and are enabled only on simulated sites. Require independent written approvals before enabling either in a future release.

- SQLite with immediate transactions makes the demo portable. SQLAlchemy and the same Alembic migration support the optional PostgreSQL container. Partial unique indexes prevent duplicate pending requests and open grants. Expired grants close before replacement. Use a dedicated database. Never run seeds against live data.
- One API process and one background thread share one latest JPEG per camera. Each poll requires a bearer token and a session ID bound to the login, grant, camera and 45-second lifetime. There is no public file URL. Removal invalidates sessions and pending jobs, and each subsequent frame rechecks permission. The mobile watchdog clears a stopped image after four seconds. Previously received bytes cannot be recalled. This one-frame transport allows independent authorization without maintaining long-running sockets. Evaluate private WebRTC with authenticated signaling and short-lived TURN or protected HLS for field use.
- The simulation samples at roughly 1 Hz. It uses a single rectangular zone per camera, normalized xyxy boxes, positive overlap and confidence at least 0.55. Three hits in five fresh samples within six seconds start one visit. Six quiet seconds end a visit. An outage leaves an uncertain sighting until observation resumes. Persisted history survives a worker restart. The box count describes a representative frame. No animal identity or species is inferred.
- The synthetic clock and labels are generated centrally. Masks are applied before JPEG encoding. No audio, video recording, snapshots, derivatives or raw preview route exists. The CLI retains its previous local output behavior.
- The Flutter session token lives in memory. Closing the app requires login. This avoids persisting tokens until platform-backed storage is integrated. No phone runs inference or receives a camera credential.

## Schema and permissions

| Records | Staff with simulated MFA | Resident |
|---|---|---|
| users, logins, devices | Seeded role, manage residents, suspend and reactivate | Own verified session and simulated device |
| sites, cameras | Add and edit simulated camera settings, change state and retire | Coarse directory plus currently permitted cameras |
| requests | Review, approve or reject | Submit or withdraw own pending request |
| grants, playback | Grant scopes and expiry, revoke, watch authorized municipal cameras | Current live grant for every frame |
| releases, incidents, reviews | Inspect boxes, review decisions and feedback | Current event grant and first sighting within the grant, flag errors |
| preferences, jobs | Own preferences and aggregate job metrics | Own mute, quiet hours and eligible recorded alerts only |
| audit | Recent decisions, actor and opaque target | Denied |

Accounts are distinct from devices. The account is obtained from the digest of a random bearer token. A grant records the user, camera, issuer, effective time, optional end and revocation metadata. Alerts require events. An incident stores the site, camera, zone, release, configuration version, times, confidence and representative boxes. The release marks the source as simulated. Review decisions are append-only application records and never relabel detections. Restricted media and secret references are reserved nullable fields. The outbox has one row per visit, user and device. The recorder checks access again as well as current device, session, freshness, quiet hours and mute. It records submission only. Real delivery, rotation and receipt are unverified.

## API examples

Open `/docs` or `/openapi.json`. Paths below are relative to `/api/v1`. Timestamps are Unix seconds UTC. Use the returned IDs at runtime. Never log bearer tokens or put them in query strings.

| Request | Result |
|---|---|
| POST /auth/challenge with `{"name":"asha","flow":"login"}` | Single-use challenge with simulated inbox code and factor, expires in 120 seconds |
| POST /auth/verify with `{"challenge":"<id>","code":"<code>","factor":"<factor>"}` | `{"token":"<session>"}` for Authorization Bearer header |
| GET /directory | Coarse aliases such as `{"alias":"Lake Walk","ward":6}` |
| POST /requests with `{"alias":"Lake Walk"}` | `{"id":"<request>"}` |
| POST /requests/{id} as staff with `{"action":"approved","seconds":300,"live":true,"events":true,"alerts":true}` | Grant ID. Omit seconds for open-ended demo access |
| GET /cameras and POST /cameras/{id}/sessions | Camera status, then session ID and expiry |
| GET /cameras/{id}/frame with X-Playback header and bearer | Masked JPEG and X-Captured header, no-store |
| PUT /device with `{"enabled":true}` | Register this login for simulated delivery |
| GET /events?state=active&offset=0&limit=20 | Authorized events. Optional camera, since and until filters |
| GET /alerts then GET /events/{id} | Recorded alert followed by a fresh access check |
| DELETE /grants/{id} as staff | Idempotent revocation. POST /logout invalidates the login and device |

The API rejects extra input fields. A second competing decision returns 409. Do not blindly resubmit mutations after a timeout. Read the current request or grant state first. Other codes include 401 for invalid credentials, 403 for prohibited operations, 404 for inaccessible records, 413 for oversized input, 422 for schema failures, 429 for limits and 503 for unavailable media or database. REST polling is the only subscription mechanism. No snapshot, export or socket bypass exists.

## Threat model and release gates

| Boundary and sensitive data | Misuse | Current control and check | Remaining risk and required action |
|---|---|---|---|
| Phone to identity, challenge and token | Impersonation, replay, stale staff role | One-use inbox, random sessions, current active account, 15-minute administrative freshness. Access tests cover forged roles, missing factor, recovery and suspension | Demo codes are visible to any caller. Before pilot use production verified identity, staff MFA, TLS, platform storage, revocation and recovery tests |
| Phone to API, grants and incident IDs | Guessing, swapping, old links | Policy at use, restricted directory, grant-period filtering, no-store. Stream tests swap camera and session, revoke, regrant and expire | Buffered copies, screen capture, browser cache behavior and mobile lifecycle need device review |
| Gateway to ingest, credentials and video | Unexpected destinations, decoder abuse | No network fetch in demo. Boundary tests reject unapproved, metadata, loopback and mismatched subnet addresses | Provision literal IPs, constrain ports and egress, reject redirects and DNS, isolate decoder with CPU, memory and timeout limits, protect secrets and rotate keys |
| Worker to relay and model, raw pixels and weights | Missing mask, stale data, untrusted deserialization | One masked frame, no fallback, stale checks and checksum test | Verify signed release manifest, immutable weights, labels, dependencies, sandbox and masks at every resolution before enabling any real output |
| API to database and evidence store, private history | Duplicate grant, data extraction or tampering | Foreign keys, partial indexes, transaction tests, no evidence objects | Separate DB roles, encrypted disks and backups, immutable external audit, object deletion and restore tests pending |
| Outbox to provider, device details | Delivery after revocation, retries or disclosure | Recorder only. Tests cover silent site, mute, stale job, transient retry and two devices | Require real token ownership, rotation, provider error mapping, generic text, receipt telemetry, no camera topics. Delivered messages cannot be recalled |

Design references include [OWASP authorization](https://cheatsheetseries.owasp.org/cheatsheets/Authorization_Cheat_Sheet.html), [SSRF prevention](https://cheatsheetseries.owasp.org/cheatsheets/Server_Side_Request_Forgery_Prevention_Cheat_Sheet.html), [MASVS](https://mas.owasp.org/MASVS/), [FastAPI security](https://fastapi.tiangolo.com/tutorial/security/first-steps/), [Flutter authenticated requests](https://docs.flutter.dev/cookbook/networking/authenticated-requests) and [Firebase ID token verification](https://firebase.google.com/docs/auth/admin/verify-id-tokens). These references do not constitute a security audit.

## Operations and privacy

- **Bootstrap**. For a future isolated pilot, two authorized officials should verify the first staff member's individual identity and MFA, bind the verified issuer and subject to a restricted admin in a one-time offline migration, record the action and disable bootstrap. Require a second administrator before any removal. No signup or API can promote a user. Never migrate the simulated identities. The optional Firebase verifier is a boundary tested with a mock. Configure an approved Firebase Admin project and SDK separately before integration.
- **Monitoring**. Check health, the last frame and state per camera, worker errors, inference count, dropped cycles, egress and job counts in `/metrics` under the versioned API. Pause review on missing masks or stale feeds. Add production probes for disk usage, queue age, login failures, clock drift, decoding errors, actual inference latency, database replication and backups. No credentials, names, exact positions, tokens or frames in logs or CI artifacts.
- **Retention**. The demo keeps only the latest masked frame in memory and expires playback rows. Other fictitious records persist with the dedicated database. Delete a disposable database only after confirming ownership and closing the server. No automatic real-data retention policy is authorized. Proposed review values are zero image retention, seven days for incident metadata, 30 days after account closure, 90 days for audit, and 30 days for encrypted backups. Require local approval, configurable deletion jobs, object and derivative deletion tests, backup expiry and legal hold rules before collecting real data.
- **Privacy review**. Record site authority, purpose, notices, excluded private spaces, accessible complaints contact and a process for authenticated correction, appeal and deletion. Confirm current Nepal requirements with municipal counsel and the relevant district authority. No resident tracking, facial recognition, public streams, deterrence or training reuse. Any new evidence collection needs separate authorization.
- **Incident response**. Stop publication and jobs, isolate the affected camera, suspend compromised sessions, preserve restricted audit evidence, rotate credentials, notify the municipal privacy lead, identify affected grants and follow approved notification procedures. Require fresh mask, revocation and network checks before reactivation.
- **Restore and rollback**. Stop writers. Copy the isolated SQLite database while closed or create an encrypted PostgreSQL dump. Restore into a separate private instance and check its migration revision, access decisions and revocations before use. Restore the matching code and schema pair. Invalidate all old logins and delivery jobs before any real restore. Never downgrade a populated database without a tested backup. Roll back a model only to a previously approved immutable release with a matching trusted SHA-256, mapping and warm-up check. Restore and real rollback drills remain pending.

## One-camera field checklist

1. Obtain written site and privacy approval, agree on daylight coverage, test zones, private areas and an incident reviewer. Keep every resident feature off. The demo must never accept a real feed.
2. Keep the Nepal Telecom PHYHOME FHR2416U ONT unchanged. Its WireGuard support is unknown. Connect its LAN to a tested gateway WAN, potentially GL-SFT1200. Isolate cameras on a separate wired or Wi-Fi subnet. Use a unique peer and subnet per site, outbound WireGuard and explicit return routes. The templates are incomplete planning aids. Consider a managed overlay such as Tailscale if approved.
3. Permit only the designated ingest host to approved camera ports. Block household and intersite routes, public forwarding, UPnP, vendor cloud and peer viewing. Test firmware, credentials, key rotation, codec and substream support, VPN throughput, Wi-Fi, sustained upload, outages and clock synchronization. Prefer RTSPS where validated.
4. Build and audit the private ingest before testing. Use one supervised pull per profile, latest-frame queues, stale rejection, jittered reconnects and fair scheduling. Test loss on one camera without disrupting another. Verify every mask before encoding. Keep audio and saving disabled. Test the provisioned YOLO adapter offline with trusted weights before linking it to a silent worker.
5. Calibrate distance and target pixel height at the actual lens and resolution. Review authorized crossings and quiet intervals independently by daylight, dusk, infrared, rain, fog, occlusion and distractors. Separate routes, sessions, locations and future dates. Treat an outage as unknown. No fixed range or accuracy is established.
6. Agree on one match per independently reviewed visit in the same camera and zone, the warning deadline, duplicate policy and outage denominator before measuring. Count unmatched alerts and duplicates as nuisance alerts. Report timely recall, precision, nuisance per online camera-day and night, p50/p95 to operator receipt, availability, uncertainty and image-level metrics. Distinguish push acceptance from actual receipt.
7. Proposed municipal review gates from the earlier methodology at commit `0da6e1f` include 30 consecutive silent days, 200 held-out visits, 100 online camera-days and 30 visits per supported setting. Proposed targets are ≥95% timely recall with lower 95% bound ≥90%, ≥90% observed recall per setting, ≥95% precision, one-sided upper 95% nuisance rate ≤0.05 per online camera-day, p95 operator receipt ≤5 seconds and ≥99% scheduled availability per camera. Keep unverified settings silent.

The current repository describes 7,340 pairs. The historical 243-image evaluation and earlier 4,595-image development report are separate. The old unified YAML was absent at inspection. External Kaggle and Roboflow rights could not be verified. Keep the 1,200 candidate night negatives separate. The separate positive inventory lists 10 IR frames from one burst, 11 night candidates, 17 twilight and eight uncertain photos. Do not count these as independent events or add them to the current release without checking overlap, labels and permissions. Review noncommercial records, attribution and detector licensing separately.

## Sizing worksheet

Planning assumptions only. Each camera sends a 2 Mb/s stream, sampled at 2 fps. Two simultaneous viewers per camera each consume 1 Mb/s. Assume 20 visits per camera-day, seven days of metadata at 2 kB per visit, decimal units and no recording.

| Resource | One camera | Seven cameras |
|---|---:|---:|
| Site upload = cameras × 2 Mb/s | 2 Mb/s | A and B each 4, C through E each 2, total 14 Mb/s |
| Central sampling = cameras × 2 fps | 2 fps | 14 fps |
| Egress = viewers × 1 Mb/s | 2 Mb/s | 14 Mb/s |
| Metadata = cameras × 20 × 7 × 2 kB | 280 kB | 1,960 kB |
| Optional 100 kB masked still per event, disabled | 14 MB | 98 MB |

Add headroom for transport, retransmits, indexing, audit, backups and peak load. The synthetic seven-camera check measures one cycle and two JPEG responses. It cannot establish network, GPU or field capacity. Provider, budget, camera, gateway, operating hours, storage policy and rollout remain open.
