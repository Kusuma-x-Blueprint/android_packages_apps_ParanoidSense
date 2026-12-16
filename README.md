# Paranoid Sense #

An application and service to manage face unlock on Paranoid Android / Pelita.

This application handles face enrollment and authentication on-device. Camera frames are checked for face presence, framing, lighting, sharpness, liveness, and optional eye attention, and all face templates are stored locally on the device using AndroidKeyStore AES-256-GCM encryption.

## Models & Licenses

| Role | Model | Variant | License |
| :--- | :--- | :--- | :--- |
| Runtime | TensorFlow Lite (`external/tensorflow`) | — | Apache-2.0 |
| Face Detection | OpenCV Zoo YuNet | `2023mar`, FP16 | MIT |
| Face Recognition | OpenCV Zoo SFace | `2021dec`, Dynamic-range INT8 | Apache-2.0 |
| Anti-Spoofing | Minivision MiniFASNetV2 | `2.7_80x80`, FP32 | Apache-2.0 |
| Eye Attention | Google MediaPipe `iris_landmark` | FP32 | Apache-2.0 |