# Deploying DeepFake Mirror to a Linux VPS (2 GB+ RAM)

Because end-to-end peak memory is **~1,342 MB** (`PeakWorkingSet64`), deploy on a Linux VPS with at least **2 GB RAM** (e.g., Hetzner CX22 / CPX11) rather than Streamlit Community Cloud's 1 GB tier.

## 1. Provision & Connect
Create an Ubuntu 24.04 (or 22.04) VPS with >= 2 GB RAM, open port `8501` (or `80`/`443` behind Caddy/Nginx), and SSH in:
```bash
ssh root@<YOUR_VPS_IP>
```

## 2. Install Docker
```bash
curl -fsSL https://get.docker.com | sh
```

## 3. Clone & Build
```bash
git clone <YOUR_REPO_URL>
cd "DeepFake Mirror/deepfake-mirror"
docker build -t deepfake-mirror .
```

## 4. Run Container
```bash
docker run -d \
  --name deepfake-mirror \
  --restart unless-stopped \
  -p 8501:8501 \
  deepfake-mirror
```

The app will be live at `http://<YOUR_VPS_IP>:8501`.
On first run, `InceptionResnetV1` (`vggface2`) and InsightFace `buffalo_l` weights will download automatically into the container's cache.
