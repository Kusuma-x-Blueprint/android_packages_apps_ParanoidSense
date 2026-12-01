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

#pragma once

#include <android/asset_manager.h>
#include <cstdint>
#include <mutex>
#include <vector>

#include <net.h>

namespace sense {

// Status codes matching co.aospa.sense.util.Constants
constexpr int kStatusOk = 0;
constexpr int kStatusFailed = 3;
constexpr int kStatusFaceNotFound = 5;
constexpr int kStatusFaceScaleTooSmall = 6;
constexpr int kStatusFaceScaleTooLarge = 7;
constexpr int kStatusFaceOffsetLeft = 8;
constexpr int kStatusFaceOffsetRight = 10;
constexpr int kStatusFaceRotatedLeft = 15;
constexpr int kStatusFaceRotatedRight = 17;
constexpr int kStatusFaceMulti = 27;
constexpr int kStatusFaceBlur = 28;
constexpr int kStatusFaceNotComplete = 29;
constexpr int kStatusDarkLight = 30;
constexpr int kStatusHighlight = 31;
constexpr int kStatusHalfShadow = 32;
constexpr int kStatusEyesClosed = 33;

struct FaceObject {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float score = 0.0f;
    float landmarks[10] = {0.0f}; // 5 points: (x0,y0)...(x4,y4)
};

struct ExtractResult {
    int status_code = kStatusFaceNotFound;
    std::vector<float> embedding;
    float liveness_score = 0.0f;
    bool is_fake = false;
    bool is_low_quality = false;
};

class NcnnFaceEngine {
public:
    NcnnFaceEngine() = default;
    ~NcnnFaceEngine();

    bool Init(AAssetManager* asset_manager, int num_threads = 4);
    void Release();
    void SetDetectArea(int left, int top, int right, int bottom);

    ExtractResult ExtractEmbedding(
        const uint8_t* nv21,
        int width,
        int height,
        int rotation_degrees,
        bool check_liveness,
        bool strict_quality,
        float liveness_threshold,
        bool require_eyes,
        float eye_threshold);

private:
    bool DetectFaces(
        const uint8_t* rgb,
        int width,
        int height,
        std::vector<FaceObject>& faces);

    void AlignFace112(
        const uint8_t* rgb,
        int width,
        int height,
        const float landmarks[10],
        uint8_t* out_rgb_112) const;

    float RunLiveness(
        const uint8_t* rgb,
        int width,
        int height,
        const FaceObject& face);

    float ComputeEyeAspectRatio(
        const uint8_t* rgb,
        int width,
        int height,
        const FaceObject& face);

    bool ComputeEmbedding(
        const uint8_t* aligned_rgb_112,
        std::vector<float>& embedding);

    std::mutex mutex_;
    bool initialized_ = false;
    bool live_loaded_ = false;
    bool eye_loaded_ = false;
    int num_threads_ = 4;

    ncnn::Net det_net_;
    ncnn::Net rec_net_;
    ncnn::Net live_net_;
    ncnn::Net eye_net_;

    // Reusable per-frame scratch buffers to avoid heap churn on low-end SoCs.
    std::vector<uint8_t> rgb_raw_;
    std::vector<uint8_t> rgb_rotated_;
};

} // namespace sense
