/*
 * Copyright (C) 2026 Pelita
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "face_engine.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <android/log.h>
#include <cpu.h>
#include <mat.h>

#define LOG_TAG "ParanoidSenseJNI"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace sense {

namespace {

constexpr const char* kDetParamAsset = "models/yunet.param";
constexpr const char* kDetBinAsset = "models/yunet.bin";
constexpr const char* kRecParamAsset = "models/sface.param";
constexpr const char* kRecBinAsset = "models/sface.bin";
constexpr const char* kLiveParamAsset = "models/minifasnet_v2.param";
constexpr const char* kLiveBinAsset = "models/minifasnet_v2.bin";
constexpr const char* kEyeParamAsset = "models/iris_landmark.param";
constexpr const char* kEyeBinAsset = "models/iris_landmark.bin";

// YuNet (OpenCV Zoo, MIT): 320x320 BGR input.
constexpr int kDetInputSize = 320;
constexpr float kDetProbThreshold = 0.60f;
constexpr float kDetNmsThreshold = 0.35f;

// SFace (OpenCV Zoo, Apache-2.0): 112x112 BGR input.
constexpr int kRecInputSize = 112;

// MiniFASNetV2 (Silent-Face-Anti-Spoofing, Apache-2.0): 80x80 BGR crop at 2.7x face scale.
constexpr int kLiveInputSize = 80;
constexpr float kLiveCropScale = 2.7f;

// MediaPipe iris_landmark (Google, Apache-2.0): 64x64 RGB eye crop per eye (71 eye landmarks).
constexpr int kEyeInputSize = 64;
constexpr float kEyeCropIodScale = 0.85f;

// Standard ArcFace / InsightFace 112x112 5-point reference landmarks.
constexpr float kRefLandmarks[5][2] = {
    {38.2946f, 51.6963f}, // left eye
    {73.5318f, 51.5014f}, // right eye
    {56.0252f, 71.7366f}, // nose tip
    {41.5493f, 92.3655f}, // left mouth corner
    {70.7299f, 92.2041f}, // right mouth corner
};

float ComputeIoU(const FaceObject& a, const FaceObject& b) {
    const float xx1 = std::max(a.x1, b.x1);
    const float yy1 = std::max(a.y1, b.y1);
    const float xx2 = std::min(a.x2, b.x2);
    const float yy2 = std::min(a.y2, b.y2);
    const float w = std::max(0.0f, xx2 - xx1);
    const float h = std::max(0.0f, yy2 - yy1);
    const float inter = w * h;
    const float area_a = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
    const float area_b = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
    const float denom = area_a + area_b - inter;
    return denom > 1e-6f ? (inter / denom) : 0.0f;
}

void ApplyNms(std::vector<FaceObject>& proposals, float nms_threshold) {
    std::sort(proposals.begin(), proposals.end(),
              [](const FaceObject& a, const FaceObject& b) {
                  return a.score > b.score;
              });

    std::vector<FaceObject> kept;
    kept.reserve(proposals.size());
    for (const auto& cand : proposals) {
        bool suppressed = false;
        for (const auto& k : kept) {
            if (ComputeIoU(cand, k) > nms_threshold) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) {
            kept.push_back(cand);
        }
    }
    proposals.swap(kept);
}

void DecodeYunetStride(
    int stride,
    const ncnn::Mat& cls_blob,
    const ncnn::Mat& obj_blob,
    const ncnn::Mat& bbox_blob,
    const ncnn::Mat& kps_blob,
    float prob_threshold,
    std::vector<FaceObject>& proposals) {

    // OpenCV Zoo YuNet 2023mar outputs per stride (1 anchor per grid cell):
    //   cls:  (h=feat_h*feat_w, w=1)
    //   obj:  (h=feat_h*feat_w, w=1)
    //   bbox: (c=4,  h=feat_h, w=feat_w) -> [dx, dy, dw, dh]
    //   kps:  (c=10, h=feat_h, w=feat_w) -> 5x [kx, ky]
    if (cls_blob.empty() || obj_blob.empty() || bbox_blob.empty()) {
        return;
    }

    const int feat_h = bbox_blob.h;
    const int feat_w = bbox_blob.w;
    const int total_cells = feat_h * feat_w;
    if (bbox_blob.c < 4 || static_cast<int>(cls_blob.total()) < total_cells ||
        static_cast<int>(obj_blob.total()) < total_cells) {
        return;
    }
    const bool has_kps = !kps_blob.empty() && kps_blob.c >= 10 &&
                         kps_blob.h == feat_h && kps_blob.w == feat_w;

    const ncnn::Mat dx_ch = bbox_blob.channel(0);
    const ncnn::Mat dy_ch = bbox_blob.channel(1);
    const ncnn::Mat dw_ch = bbox_blob.channel(2);
    const ncnn::Mat dh_ch = bbox_blob.channel(3);

    for (int y = 0; y < feat_h; ++y) {
        const float* dx_row = dx_ch.row(y);
        const float* dy_row = dy_ch.row(y);
        const float* dw_row = dw_ch.row(y);
        const float* dh_row = dh_ch.row(y);

        for (int x = 0; x < feat_w; ++x) {
            const int idx = y * feat_w + x;
            const float cls = std::clamp(cls_blob[idx], 0.0f, 1.0f);
            const float obj = std::clamp(obj_blob[idx], 0.0f, 1.0f);
            const float score = std::sqrt(cls * obj);
            if (score < prob_threshold) {
                continue;
            }

            const float cx = (static_cast<float>(x) + dx_row[x]) * stride;
            const float cy = (static_cast<float>(y) + dy_row[x]) * stride;
            const float bw = std::exp(dw_row[x]) * stride;
            const float bh = std::exp(dh_row[x]) * stride;

            FaceObject face;
            face.score = score;
            face.x1 = cx - 0.5f * bw;
            face.y1 = cy - 0.5f * bh;
            face.x2 = cx + 0.5f * bw;
            face.y2 = cy + 0.5f * bh;

            if (has_kps) {
                for (int k = 0; k < 5; ++k) {
                    const float kx = kps_blob.channel(2 * k).row(y)[x];
                    const float ky = kps_blob.channel(2 * k + 1).row(y)[x];
                    face.landmarks[2 * k] = (static_cast<float>(x) + kx) * stride;
                    face.landmarks[2 * k + 1] = (static_cast<float>(y) + ky) * stride;
                }
            }
            proposals.push_back(face);
        }
    }
}

// Computes the inverse 2D similarity transform (dst -> src) mapping 5 detected
// landmarks onto the 112x112 ArcFace reference template via closed-form least squares.
void ComputeInverseSimilarityTransform(const float src_pts[10], float tm_inv[6]) {
    double src_mx = 0.0, src_my = 0.0;
    double dst_mx = 0.0, dst_my = 0.0;
    for (int i = 0; i < 5; ++i) {
        src_mx += src_pts[2 * i];
        src_my += src_pts[2 * i + 1];
        dst_mx += kRefLandmarks[i][0];
        dst_my += kRefLandmarks[i][1];
    }
    src_mx /= 5.0;
    src_my /= 5.0;
    dst_mx /= 5.0;
    dst_my /= 5.0;

    double num_a = 0.0;
    double num_b = 0.0;
    double denom = 0.0;
    for (int i = 0; i < 5; ++i) {
        const double sx = src_pts[2 * i] - src_mx;
        const double sy = src_pts[2 * i + 1] - src_my;
        const double dx = kRefLandmarks[i][0] - dst_mx;
        const double dy = kRefLandmarks[i][1] - dst_my;
        num_a += sx * dx + sy * dy;
        num_b += sx * dy - sy * dx;
        denom += sx * sx + sy * sy;
    }

    if (denom < 1e-9) {
        tm_inv[0] = 1.0f; tm_inv[1] = 0.0f; tm_inv[2] = 0.0f;
        tm_inv[3] = 0.0f; tm_inv[4] = 1.0f; tm_inv[5] = 0.0f;
        return;
    }

    const double a = num_a / denom;
    const double b = num_b / denom;
    const double tx = dst_mx - (a * src_mx - b * src_my);
    const double ty = dst_my - (b * src_mx + a * src_my);

    const double det = a * a + b * b;
    if (det < 1e-9) {
        tm_inv[0] = 1.0f; tm_inv[1] = 0.0f; tm_inv[2] = 0.0f;
        tm_inv[3] = 0.0f; tm_inv[4] = 1.0f; tm_inv[5] = 0.0f;
        return;
    }

    tm_inv[0] = static_cast<float>(a / det);
    tm_inv[1] = static_cast<float>(b / det);
    tm_inv[2] = static_cast<float>(-(a * tx + b * ty) / det);
    tm_inv[3] = static_cast<float>(-b / det);
    tm_inv[4] = static_cast<float>(a / det);
    tm_inv[5] = static_cast<float>((b * tx - a * ty) / det);
}

int RotationDegreesToExifType(int degrees) {
    const int norm = ((degrees % 360) + 360) % 360;
    switch (norm) {
        case 90:  return 6;
        case 180: return 3;
        case 270: return 8;
        default:  return 1;
    }
}

// Evaluates lighting (dark/highlight/half-shadow) and sharpness (Laplacian variance)
// on the aligned 112x112 RGB face crop. Returns kStatusOk if acceptable.
int EvaluateImageQuality(const uint8_t* rgb_112, bool strict_quality, bool& out_low_quality) {
    out_low_quality = false;
    uint8_t gray[kRecInputSize * kRecInputSize];

    double sum_left = 0.0;
    double sum_right = 0.0;
    const int half_w = kRecInputSize / 2;
    const int half_pixels = half_w * kRecInputSize;

    for (int y = 0; y < kRecInputSize; ++y) {
        const int row_off = y * kRecInputSize;
        for (int x = 0; x < kRecInputSize; ++x) {
            const int idx = (row_off + x) * 3;
            const float luma = 0.299f * rgb_112[idx] +
                               0.587f * rgb_112[idx + 1] +
                               0.114f * rgb_112[idx + 2];
            gray[row_off + x] = static_cast<uint8_t>(std::clamp(luma, 0.0f, 255.0f));
            if (x < half_w) {
                sum_left += luma;
            } else {
                sum_right += luma;
            }
        }
    }

    const double mean_left = sum_left / half_pixels;
    const double mean_right = sum_right / half_pixels;
    const double mean_luma = 0.5 * (mean_left + mean_right);

    const double dark_thresh = strict_quality ? 42.0 : 18.0;
    const double high_thresh = strict_quality ? 225.0 : 245.0;
    if (mean_luma < dark_thresh) {
        out_low_quality = true;
        return kStatusDarkLight;
    }
    if (mean_luma > high_thresh) {
        out_low_quality = true;
        return kStatusHighlight;
    }
    if (strict_quality && std::abs(mean_left - mean_right) > 58.0) {
        out_low_quality = true;
        return kStatusHalfShadow;
    }

    // 4-neighbor Laplacian variance for blur detection on interior pixels.
    double lap_sum = 0.0;
    double lap_sq_sum = 0.0;
    const int inner_count = (kRecInputSize - 2) * (kRecInputSize - 2);
    for (int y = 1; y < kRecInputSize - 1; ++y) {
        const uint8_t* prev = gray + (y - 1) * kRecInputSize;
        const uint8_t* curr = gray + y * kRecInputSize;
        const uint8_t* next = gray + (y + 1) * kRecInputSize;
        for (int x = 1; x < kRecInputSize - 1; ++x) {
            const double lap = static_cast<double>(prev[x]) +
                               static_cast<double>(next[x]) +
                               static_cast<double>(curr[x - 1]) +
                               static_cast<double>(curr[x + 1]) -
                               4.0 * static_cast<double>(curr[x]);
            lap_sum += lap;
            lap_sq_sum += lap * lap;
        }
    }
    const double lap_mean = lap_sum / inner_count;
    const double lap_var = (lap_sq_sum / inner_count) - (lap_mean * lap_mean);

    const double blur_thresh = strict_quality ? 35.0 : 12.0;
    if (lap_var < blur_thresh) {
        out_low_quality = true;
        return kStatusFaceBlur;
    }

    return kStatusOk;
}

} // namespace

NcnnFaceEngine::~NcnnFaceEngine() {
    Release();
}

bool NcnnFaceEngine::Init(AAssetManager* asset_manager, int num_threads) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (initialized_) {
        return true;
    }
    if (!asset_manager) {
        LOGE("AssetManager is null");
        return false;
    }

    num_threads_ = std::max(1, num_threads);

    // Enable FP16 kernels only when ARMv8.2+ ASIMDHP is available; older SoCs
    // such as Cortex-A53 (ARMv8.0-A) and 32-bit ARM stay on FP32/NEON.
    const bool has_fp16 = ncnn::cpu_support_arm_asimdhp() != 0;
    auto configure_opt = [this, has_fp16](ncnn::Option& opt) {
        opt.num_threads = num_threads_;
        opt.use_vulkan_compute = false;
        opt.use_fp16_packed = has_fp16;
        opt.use_fp16_storage = has_fp16;
        opt.use_fp16_arithmetic = has_fp16;
        opt.use_packing_layout = true;
    };

    configure_opt(det_net_.opt);
    configure_opt(rec_net_.opt);
    configure_opt(live_net_.opt);
    configure_opt(eye_net_.opt);

    if (det_net_.load_param(asset_manager, kDetParamAsset) != 0 ||
        det_net_.load_model(asset_manager, kDetBinAsset) != 0) {
        LOGE("Failed to load YuNet detector model from assets (%s, %s)",
             kDetParamAsset, kDetBinAsset);
        det_net_.clear();
        return false;
    }

    if (rec_net_.load_param(asset_manager, kRecParamAsset) != 0 ||
        rec_net_.load_model(asset_manager, kRecBinAsset) != 0) {
        LOGE("Failed to load recognition model from assets (%s, %s)",
             kRecParamAsset, kRecBinAsset);
        det_net_.clear();
        rec_net_.clear();
        return false;
    }

    if (live_net_.load_param(asset_manager, kLiveParamAsset) == 0 &&
        live_net_.load_model(asset_manager, kLiveBinAsset) == 0) {
        live_loaded_ = true;
    } else {
        live_loaded_ = false;
        live_net_.clear();
        LOGW("MiniFASNetV2 liveness model not found in assets; running without FAS");
    }

    if (eye_net_.load_param(asset_manager, kEyeParamAsset) == 0 &&
        eye_net_.load_model(asset_manager, kEyeBinAsset) == 0) {
        eye_loaded_ = true;
    } else {
        eye_loaded_ = false;
        eye_net_.clear();
        LOGW("Landmark model not found in assets; require-eyes check disabled");
    }

    initialized_ = true;
    LOGI("NcnnFaceEngine initialized (threads=%d, fp16=%d, liveness=%d, eyes=%d)",
         num_threads_, has_fp16 ? 1 : 0, live_loaded_ ? 1 : 0, eye_loaded_ ? 1 : 0);
    return true;
}

void NcnnFaceEngine::Release() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!initialized_) {
        return;
    }
    det_net_.clear();
    rec_net_.clear();
    live_net_.clear();
    eye_net_.clear();
    rgb_raw_.clear();
    rgb_raw_.shrink_to_fit();
    rgb_rotated_.clear();
    rgb_rotated_.shrink_to_fit();
    live_loaded_ = false;
    eye_loaded_ = false;
    initialized_ = false;
    LOGI("NcnnFaceEngine released");
}

void NcnnFaceEngine::SetDetectArea(int /*left*/, int /*top*/, int /*right*/, int /*bottom*/) {
    // Full-frame detection with geometric/centering gates is handled in ExtractEmbedding.
}

bool NcnnFaceEngine::DetectFaces(
    const uint8_t* rgb,
    int width,
    int height,
    std::vector<FaceObject>& faces) {

    faces.clear();

    float scale = 1.0f;
    int new_w = width;
    int new_h = height;
    if (width >= height) {
        scale = static_cast<float>(kDetInputSize) / static_cast<float>(width);
        new_w = kDetInputSize;
        new_h = std::max(1, static_cast<int>(std::round(height * scale)));
    } else {
        scale = static_cast<float>(kDetInputSize) / static_cast<float>(height);
        new_h = kDetInputSize;
        new_w = std::max(1, static_cast<int>(std::round(width * scale)));
    }

    // YuNet expects raw [0..255] BGR input (no mean/norm subtraction).
    ncnn::Mat in = ncnn::Mat::from_pixels_resize(
        rgb, ncnn::Mat::PIXEL_RGB2BGR, width, height, new_w, new_h);

    const int wpad = kDetInputSize - new_w;
    const int hpad = kDetInputSize - new_h;
    ncnn::Mat in_pad;
    ncnn::copy_make_border(in, in_pad, 0, hpad, 0, wpad, ncnn::BORDER_CONSTANT, 0.0f);

    ncnn::Extractor ex = det_net_.create_extractor();
    const auto& det_inputs = det_net_.input_names();
    if (det_inputs.empty()) {
        LOGE("Detector model has no inputs");
        return false;
    }
    ex.input(det_inputs[0], in_pad);

    std::vector<FaceObject> proposals;
    const int strides[3] = {8, 16, 32};
    const char* cls_names[3] = {"out0", "out1", "out2"};
    const char* obj_names[3] = {"out3", "out4", "out5"};
    const char* bbox_names[3] = {"out6", "out7", "out8"};
    const char* kps_names[3] = {"out9", "out10", "out11"};

    for (int i = 0; i < 3; ++i) {
        ncnn::Mat cls_blob, obj_blob, bbox_blob, kps_blob;
        ex.extract(cls_names[i], cls_blob);
        ex.extract(obj_names[i], obj_blob);
        ex.extract(bbox_names[i], bbox_blob);
        ex.extract(kps_names[i], kps_blob);
        DecodeYunetStride(
            strides[i], cls_blob, obj_blob, bbox_blob, kps_blob,
            kDetProbThreshold, proposals);
    }

    ApplyNms(proposals, kDetNmsThreshold);

    for (auto& obj : proposals) {
        obj.x1 = std::clamp(obj.x1 / scale, 0.0f, static_cast<float>(width - 1));
        obj.y1 = std::clamp(obj.y1 / scale, 0.0f, static_cast<float>(height - 1));
        obj.x2 = std::clamp(obj.x2 / scale, 0.0f, static_cast<float>(width - 1));
        obj.y2 = std::clamp(obj.y2 / scale, 0.0f, static_cast<float>(height - 1));
        for (int k = 0; k < 5; ++k) {
            obj.landmarks[2 * k] = std::clamp(
                obj.landmarks[2 * k] / scale, 0.0f, static_cast<float>(width - 1));
            obj.landmarks[2 * k + 1] = std::clamp(
                obj.landmarks[2 * k + 1] / scale, 0.0f, static_cast<float>(height - 1));
        }
        faces.push_back(obj);
    }
    return true;
}

void NcnnFaceEngine::AlignFace112(
    const uint8_t* rgb,
    int width,
    int height,
    const float landmarks[10],
    uint8_t* out_rgb_112) const {

    float tm_inv[6];
    ComputeInverseSimilarityTransform(landmarks, tm_inv);
    ncnn::warpaffine_bilinear_c3(
        rgb, width, height,
        out_rgb_112, kRecInputSize, kRecInputSize,
        tm_inv);
}

float NcnnFaceEngine::RunLiveness(
    const uint8_t* rgb,
    int width,
    int height,
    const FaceObject& face) {

    if (!live_loaded_) {
        return 1.0f;
    }

    const int box_x = static_cast<int>(face.x1);
    const int box_y = static_cast<int>(face.y1);
    const int box_w = std::max(1, static_cast<int>(face.x2 - face.x1 + 1.0f));
    const int box_h = std::max(1, static_cast<int>(face.y2 - face.y1 + 1.0f));

    const float scale = std::min(
        kLiveCropScale,
        std::min(static_cast<float>(width - 1) / static_cast<float>(box_w),
                 static_cast<float>(height - 1) / static_cast<float>(box_h)));

    const int center_x = box_x + box_w / 2;
    const int center_y = box_y + box_h / 2;
    const int new_w = std::max(1, static_cast<int>(box_w * scale));
    const int new_h = std::max(1, static_cast<int>(box_h * scale));

    int x1 = center_x - new_w / 2;
    int y1 = center_y - new_h / 2;
    int x2 = x1 + new_w;
    int y2 = y1 + new_h;

    if (x1 < 0) { x2 -= x1; x1 = 0; }
    if (y1 < 0) { y2 -= y1; y1 = 0; }
    if (x2 > width)  { x1 -= (x2 - width);  x2 = width; }
    if (y2 > height) { y1 -= (y2 - height); y2 = height; }

    x1 = std::clamp(x1, 0, width - 1);
    y1 = std::clamp(y1, 0, height - 1);
    const int roi_w = std::clamp(x2 - x1, 1, width - x1);
    const int roi_h = std::clamp(y2 - y1, 1, height - y1);

    // MiniFASNetV2 expects raw [0..255] BGR 80x80 input.
    ncnn::Mat in = ncnn::Mat::from_pixels_roi_resize(
        rgb, ncnn::Mat::PIXEL_RGB2BGR,
        width, height,
        x1, y1, roi_w, roi_h,
        kLiveInputSize, kLiveInputSize);

    const auto& live_inputs = live_net_.input_names();
    const auto& live_outputs = live_net_.output_names();
    if (live_inputs.empty() || live_outputs.empty()) {
        return 1.0f;
    }

    ncnn::Extractor ex = live_net_.create_extractor();
    ex.input(live_inputs[0], in);

    ncnn::Mat out;
    if (ex.extract(live_outputs[0], out) != 0 || out.total() < 2) {
        return 0.0f;
    }
    // Class index 1 is real face probability after softmax.
    return std::clamp(out[1], 0.0f, 1.0f);
}

float NcnnFaceEngine::ComputeEyeAspectRatio(
    const uint8_t* rgb,
    int width,
    int height,
    const FaceObject& face) {

    if (!eye_loaded_) {
        return 1.0f;
    }

    // Crop a square 64x64 RGB ROI around each eye using YuNet's left/right eye landmarks
    // scaled by inter-ocular distance (IOD) for Google MediaPipe iris_landmark.
    const float lx = face.landmarks[0];
    const float ly = face.landmarks[1];
    const float rx = face.landmarks[2];
    const float ry = face.landmarks[3];
    const float iod = std::hypot(rx - lx, ry - ly);
    if (iod < 4.0f) {
        return 1.0f;
    }

    const int side = std::max(16, static_cast<int>(std::round(iod * kEyeCropIodScale)));
    const float norm_vals[3] = {1.0f / 255.0f, 1.0f / 255.0f, 1.0f / 255.0f};

    auto compute_single_eye_ear = [&](float cx_f, float cy_f, bool flip_horizontal, float& ear_out) -> bool {
        const int cx = static_cast<int>(std::round(cx_f));
        const int cy = static_cast<int>(std::round(cy_f));
        int x1 = cx - side / 2;
        int y1 = cy - side / 2;
        int x2 = x1 + side;
        int y2 = y1 + side;
        if (x1 < 0) { x2 -= x1; x1 = 0; }
        if (y1 < 0) { y2 -= y1; y1 = 0; }
        if (x2 > width)  { x1 -= (x2 - width);  x2 = width; }
        if (y2 > height) { y1 -= (y2 - height); y2 = height; }

        x1 = std::clamp(x1, 0, width - 1);
        y1 = std::clamp(y1, 0, height - 1);
        const int roi_w = std::clamp(x2 - x1, 1, width - x1);
        const int roi_h = std::clamp(y2 - y1, 1, height - y1);

        ncnn::Mat in = ncnn::Mat::from_pixels_roi_resize(
            rgb, ncnn::Mat::PIXEL_RGB,
            width, height,
            x1, y1, roi_w, roi_h,
            kEyeInputSize, kEyeInputSize);

        // MediaPipe iris_landmark is trained on image-left eyes only; horizontally flip
        // the image-right eye crop so its orientation matches.
        if (flip_horizontal) {
            for (int c = 0; c < in.c; ++c) {
                ncnn::Mat ch = in.channel(c);
                for (int y = 0; y < ch.h; ++y) {
                    float* row = ch.row(y);
                    for (int x = 0; x < ch.w / 2; ++x) {
                        std::swap(row[x], row[ch.w - 1 - x]);
                    }
                }
            }
        }

        // MediaPipe iris_landmark expects RGB normalized to [0.0, 1.0] (zero_center: false).
        in.substract_mean_normalize(nullptr, norm_vals);

        ncnn::Extractor ex = eye_net_.create_extractor();
        ex.input("in0", in);

        ncnn::Mat out;
        if (ex.extract("out0", out) != 0 || out.c * out.h * out.w < 71 * 3) {
            return false;
        }

        // conv_148 outputs a 3D Mat (c=213, h=1, w=1) where each channel is 16-byte aligned
        // (cstep=4 floats), so read via out.channel(k)[0] instead of linear out[k].
        auto val = [&](int k) -> float {
            return (out.dims == 3 && out.w == 1 && out.h == 1) ? out.channel(k)[0] : out[k];
        };

        auto pt_dist = [&](int idx_a, int idx_b) -> float {
            const float dx = val(idx_a * 3) - val(idx_b * 3);
            const float dy = val(idx_a * 3 + 1) - val(idx_b * 3 + 1);
            return std::sqrt(dx * dx + dy * dy);
        };

        // Official MediaPipe iris_landmark 71-point eye contour (iris_renderer_cpu.pbtxt):
        //   Lower contour (0..8): 0 (outer corner), 3, 4 (center), 5, 8 (inner corner)
        //   Upper contour (9..14): 9, 10, 11, 12, 13, 14
        const float horiz = pt_dist(0, 8);
        if (horiz < 1e-3f) {
            return false;
        }
        ear_out = (pt_dist(10, 3) + pt_dist(11, 4) + pt_dist(12, 4) + pt_dist(13, 5)) / (4.0f * horiz);
        return true;
    };

    float left_ear = 1.0f;
    float right_ear = 1.0f;
    if (!compute_single_eye_ear(lx, ly, false, left_ear) ||
        !compute_single_eye_ear(rx, ry, true, right_ear)) {
        return 1.0f;
    }

    return 0.5f * (left_ear + right_ear);
}

bool NcnnFaceEngine::ComputeEmbedding(
    const uint8_t* aligned_rgb_112,
    std::vector<float>& embedding) {

    // OpenCV Zoo SFace expects raw [0..255] BGR 112x112 input;
    // (x - 127.5) * 0.0078125 normalization is baked into sface.param.
    ncnn::Mat in = ncnn::Mat::from_pixels(
        aligned_rgb_112, ncnn::Mat::PIXEL_RGB2BGR, kRecInputSize, kRecInputSize);

    const auto& rec_inputs = rec_net_.input_names();
    const auto& rec_outputs = rec_net_.output_names();
    if (rec_inputs.empty() || rec_outputs.empty()) {
        LOGE("Recognition model missing input/output blobs");
        return false;
    }

    ncnn::Extractor ex = rec_net_.create_extractor();
    ex.input(rec_inputs[0], in);

    ncnn::Mat out;
    if (ex.extract(rec_outputs[0], out) != 0 || out.empty()) {
        LOGE("Failed to extract face embedding");
        return false;
    }

    const int dim = static_cast<int>(out.total());
    embedding.resize(dim);
    double sum_sq = 0.0;
    for (int i = 0; i < dim; ++i) {
        const float v = out[i];
        embedding[i] = v;
        sum_sq += static_cast<double>(v) * static_cast<double>(v);
    }
    const float norm = static_cast<float>(std::sqrt(sum_sq));
    if (norm > 1e-12f) {
        for (int i = 0; i < dim; ++i) {
            embedding[i] /= norm;
        }
    }
    return true;
}

ExtractResult NcnnFaceEngine::ExtractEmbedding(
    const uint8_t* nv21,
    int width,
    int height,
    int rotation_degrees,
    bool check_liveness,
    bool strict_quality,
    float liveness_threshold,
    bool require_eyes,
    float eye_threshold) {

    ExtractResult result;
    std::lock_guard<std::mutex> lock(mutex_);

    if (!initialized_ || !nv21 || width <= 0 || height <= 0) {
        result.status_code = kStatusFailed;
        return result;
    }

    // 1. Convert NV21 -> RGB using reusable scratch buffer
    const size_t raw_bytes = static_cast<size_t>(width) * height * 3;
    if (rgb_raw_.size() < raw_bytes) {
        rgb_raw_.resize(raw_bytes);
    }
    ncnn::yuv420sp2rgb(nv21, width, height, rgb_raw_.data());

    // 2. Rotate to upright portrait orientation if sensor is rotated
    const int exif_type = RotationDegreesToExifType(rotation_degrees);
    int upright_w = width;
    int upright_h = height;
    const uint8_t* rgb_upright = rgb_raw_.data();

    if (exif_type != 1) {
        if (exif_type == 6 || exif_type == 8) {
            upright_w = height;
            upright_h = width;
        }
        const size_t rot_bytes = static_cast<size_t>(upright_w) * upright_h * 3;
        if (rgb_rotated_.size() < rot_bytes) {
            rgb_rotated_.resize(rot_bytes);
        }
        ncnn::kanna_rotate_c3(
            rgb_raw_.data(), width, height,
            rgb_rotated_.data(), upright_w, upright_h, exif_type);
        rgb_upright = rgb_rotated_.data();
    }

    // 3. Detect faces + 5-point landmarks
    std::vector<FaceObject> faces;
    if (!DetectFaces(rgb_upright, upright_w, upright_h, faces)) {
        result.status_code = kStatusFailed;
        return result;
    }
    if (faces.empty()) {
        result.status_code = kStatusFaceNotFound;
        return result;
    }
    if (faces.size() > 1) {
        result.status_code = kStatusFaceMulti;
        return result;
    }

    const FaceObject& face = faces[0];
    const float face_w = face.x2 - face.x1;
    const float face_h = face.y2 - face.y1;
    const float min_dim = static_cast<float>(std::min(upright_w, upright_h));

    // 4. Geometric, centering, and pose gates
    const float min_scale = strict_quality ? 0.22f : 0.16f;
    if (face_w < min_dim * min_scale || face_h < min_dim * min_scale) {
        result.status_code = kStatusFaceScaleTooSmall;
        return result;
    }
    if (face_w > min_dim * 0.90f || face_h > static_cast<float>(upright_h) * 0.90f) {
        result.status_code = kStatusFaceScaleTooLarge;
        return result;
    }
    const float margin = 4.0f;
    if (strict_quality) {
        // Enrollment requires the entire face bounding box to stay inside the frame.
        if (face.x1 <= margin || face.y1 <= margin ||
            face.x2 >= static_cast<float>(upright_w) - margin ||
            face.y2 >= static_cast<float>(upright_h) - margin) {
            result.status_code = kStatusFaceNotComplete;
            return result;
        }
    } else {
        // During unlock, only require all 5 facial landmarks (eyes, nose, mouth) to be
        // inside the frame so slightly off-center holds still match immediately.
        for (int k = 0; k < 5; ++k) {
            const float lx = face.landmarks[2 * k];
            const float ly = face.landmarks[2 * k + 1];
            if (lx <= margin || ly <= margin ||
                lx >= static_cast<float>(upright_w) - margin ||
                ly >= static_cast<float>(upright_h) - margin) {
                result.status_code = kStatusFaceNotComplete;
                return result;
            }
        }
    }

    if (strict_quality) {
        const float face_cx = 0.5f * (face.x1 + face.x2);
        if (face_cx < static_cast<float>(upright_w) * 0.25f) {
            result.status_code = kStatusFaceOffsetLeft;
            return result;
        }
        if (face_cx > static_cast<float>(upright_w) * 0.75f) {
            result.status_code = kStatusFaceOffsetRight;
            return result;
        }

        const float eye_dist = face.landmarks[2] - face.landmarks[0];
        if (eye_dist > 5.0f) {
            const float nose_ratio = (face.landmarks[4] - face.landmarks[0]) / eye_dist;
            if (nose_ratio < 0.26f) {
                result.status_code = kStatusFaceRotatedLeft;
                return result;
            }
            if (nose_ratio > 0.74f) {
                result.status_code = kStatusFaceRotatedRight;
                return result;
            }
        }
    }

    // 5. 5-point similarity alignment to 112x112 RGB
    uint8_t aligned_rgb[kRecInputSize * kRecInputSize * 3];
    AlignFace112(rgb_upright, upright_w, upright_h, face.landmarks, aligned_rgb);

    // 6. Lighting and sharpness quality gate
    bool low_quality = false;
    const int quality_status = EvaluateImageQuality(aligned_rgb, strict_quality, low_quality);
    result.is_low_quality = low_quality;
    if (quality_status != kStatusOk) {
        result.status_code = quality_status;
        return result;
    }

    // 7. Passive 2D anti-spoofing (MiniFASNetV2)
    if (check_liveness && live_loaded_ && liveness_threshold > 0.0f) {
        const float live_score = RunLiveness(rgb_upright, upright_w, upright_h, face);
        result.liveness_score = live_score;
        if (live_score < liveness_threshold) {
            result.is_fake = true;
            result.status_code = kStatusFailed;
            return result;
        }
    } else {
        result.liveness_score = 1.0f;
    }

    // 8. Require open eyes (MediaPipe iris_landmark 71-point EAR) when enabled
    if (require_eyes && eye_loaded_ && eye_threshold > 0.0f) {
        const float ear = ComputeEyeAspectRatio(rgb_upright, upright_w, upright_h, face);
        if (ear < eye_threshold) {
            result.status_code = kStatusEyesClosed;
            return result;
        }
    }

    // 9. Extract L2-normalized face embedding
    if (!ComputeEmbedding(aligned_rgb, result.embedding)) {
        result.status_code = kStatusFailed;
        return result;
    }

    result.status_code = kStatusOk;
    return result;
}

} // namespace sense
