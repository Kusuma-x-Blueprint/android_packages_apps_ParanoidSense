# Paranoid Sense

An application and service to manage face unlock on Paranoid Android / Pelita.

## Face Recognition Backend

Paranoid Sense uses an on-device NCNN inference pipeline (`libparanoidsense_jni`) with all biometric data processed and stored locally:

- **Detection & Landmarks**: SCRFD-500M-KPS (`assets/models/scrfd_500m_kps.{param,bin}`) for face detection and 5-point facial landmark localization.
- **Alignment**: 5-point similarity transform warping detected faces to `112x112` RGB.
- **Quality Gates**: Geometric size, centering, head pose (yaw), lighting (dark/highlight/half-shadow), and sharpness (Laplacian variance) checks.
- **Anti-Spoofing**: MiniFASNetV2 (`assets/models/minifasnet_v2.{param,bin}`) passive 2D liveness detection.
- **Require Open Eyes**: 106-point facial landmark detector (`assets/models/pfld.{param,bin}`) computing Eye Aspect Ratio (EAR) when attention checking is enabled.
- **Recognition**: MobileFaceNet (`assets/models/mobilefacenet.{param,bin}`) producing 128-D L2-normalized embeddings matched via cosine similarity.
- **Template Storage**: Enrolled face embeddings are encrypted locally using AndroidKeyStore AES-256-GCM (`TemplateStore`).

## Third-Party Components

- **NCNN** (`third_party/ncnn/`): BSD-3-Clause (Tencent).
- **MiniFASNetV2** (`assets/models/minifasnet_v2.*`): Apache-2.0 (Minivision `Silent-Face-Anti-Spoofing`).
- **SCRFD-500M-KPS, MobileFaceNet & 106-Point Landmarks** (`assets/models/scrfd_500m_kps.*`, `assets/models/mobilefacenet.*`, `assets/models/pfld.*`): Non-commercial research model weights (InsightFace / ZQCNN / community NCNN conversions).
