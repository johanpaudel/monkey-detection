# Planned system architecture

All cameras belong to the municipality. The municipality administers cameras and user permissions. A resident sees a camera and its alerts only after access is approved. Multiple residents may share access to the same camera.

The pilot path is camera to private site network to encrypted connection to central video ingest to detector worker to detection records to permission-checked backend to mobile application. The backend must check permissions for live streams, past detections, and notifications independently. Camera credentials remain on the server. A streaming gateway should reuse one camera connection for multiple viewers.

The first release in this repository implements only local inference on one source. It does not implement the VPN, cloud ingest, user accounts, permission checks, database, app, or notifications. These should be developed and tested after a one-camera field trial.

The training dataset combines curated open-licensed and noncommercial wildlife sources documented in [dataset.md](dataset.md) and `data/NOTICE.txt`. Review source image rights and the detector framework license before municipal distribution. Do not publish camera URLs, credentials, private video, or trained weights without reviewing access and licenses.

