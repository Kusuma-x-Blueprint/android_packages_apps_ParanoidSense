# Paranoid Sense

An application and service to manage face unlock on Paranoid Android / Pelita.

## Face Recognition Backend

Paranoid Sense uses a pure-Kotlin on-device TensorFlow Lite inference pipeline (`TfliteFaceEngine`, built against AOSP in-tree `tensorflowlite_java` / `libtensorflowlite_jni` with zero custom JNI code) with all biometric data processed and stored locally:

- **Detection & Landmarks**: OpenCV Zoo YuNet (`assets/models/yunet.tflite`) for face detection and 5-point facial landmark localization (`320x320` BGR).
- **Alignment**: 5-point similarity transform warping detected faces to `112x112` RGB.
- **Quality Gates**: Geometric size, centering, head pose (yaw), lighting (dark/highlight/half-shadow), and sharpness (Laplacian variance) checks.
- **Anti-Spoofing**: Minivision MiniFASNetV2 (`assets/models/minifasnet_v2.tflite`) passive 2D liveness detection (`80x80` BGR).
- **Require Open Eyes**: Google MediaPipe `iris_landmark` (`assets/models/iris_landmark.tflite`) computing per-eye Eye Aspect Ratio (EAR) from 71-point eye contours on `64x64` RGB eye crops when attention checking is enabled.
- **Recognition**: OpenCV Zoo SFace (`assets/models/sface.tflite`) producing 128-D L2-normalized embeddings matched via cosine similarity.
- **Template Storage**: Enrolled face embeddings are encrypted locally using AndroidKeyStore AES-256-GCM (`TemplateStore`).

## Third-Party Components

- **TensorFlow Lite** (`external/tensorflow`): Apache-2.0 (in-tree AOSP `tensorflowlite_java` / `libtensorflowlite_jni`).
- **YuNet** (`assets/models/yunet.tflite`): MIT (OpenCV Zoo `face_detection_yunet_2023mar`, FP16).
- **SFace** (`assets/models/sface.tflite`): Apache-2.0 (OpenCV Zoo `face_recognition_sface_2021dec`, dynamic-range INT8).
- **MiniFASNetV2** (`assets/models/minifasnet_v2.tflite`): Apache-2.0 (Minivision `Silent-Face-Anti-Spoofing`).
- **MediaPipe Iris Landmark** (`assets/models/iris_landmark.tflite`): Apache-2.0 (Google MediaPipe `iris_landmark`).
