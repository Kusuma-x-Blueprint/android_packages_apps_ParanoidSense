# Paranoid Sense

An application and service to manage face unlock on Paranoid Android / Pelita.

## Face Recognition Backend

Paranoid Sense uses an on-device NCNN inference pipeline (`libparanoidsense_jni`) with all biometric data processed and stored locally:

- **Detection & Landmarks**: OpenCV Zoo YuNet (`assets/models/yunet.{param,bin}`) for face detection and 5-point facial landmark localization.
- **Alignment**: 5-point similarity transform warping detected faces to `112x112` RGB.
- **Quality Gates**: Geometric size, centering, head pose (yaw), lighting (dark/highlight/half-shadow), and sharpness (Laplacian variance) checks.
- **Anti-Spoofing**: MiniFASNetV2 (`assets/models/minifasnet_v2.{param,bin}`) passive 2D liveness detection.
- **Require Open Eyes**: Google MediaPipe `iris_landmark` (`assets/models/iris_landmark.{param,bin}`) computing per-eye Eye Aspect Ratio (EAR) from 71-point eye contours on `64x64` RGB eye crops when attention checking is enabled.
- **Recognition**: OpenCV Zoo SFace (`assets/models/sface.{param,bin}`) producing 128-D L2-normalized embeddings matched via cosine similarity.
- **Template Storage**: Enrolled face embeddings are encrypted locally using AndroidKeyStore AES-256-GCM (`TemplateStore`).

## Third-Party Components

- **NCNN** (`third_party/ncnn/`): BSD-3-Clause (Tencent).
- **YuNet** (`assets/models/yunet.*`): MIT (OpenCV Zoo `face_detection_yunet_2023mar`).
- **SFace** (`assets/models/sface.*`): Apache-2.0 (OpenCV Zoo `face_recognition_sface_2021dec`, FP16).
- **MiniFASNetV2** (`assets/models/minifasnet_v2.*`): Apache-2.0 (Minivision `Silent-Face-Anti-Spoofing`).
- **MediaPipe Iris Landmark** (`assets/models/iris_landmark.*`): Apache-2.0 (Google MediaPipe `iris_landmark`, FP16).
