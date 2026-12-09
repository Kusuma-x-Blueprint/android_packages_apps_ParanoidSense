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

#include <android/asset_manager_jni.h>
#include <jni.h>
#include <algorithm>
#include <cstdint>

#include "face_engine.h"

namespace {

sense::NcnnFaceEngine* FromHandle(jlong handle) {
    return reinterpret_cast<sense::NcnnFaceEngine*>(static_cast<intptr_t>(handle));
}

} // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_co_aospa_sense_vendor_NcnnFaceEngine_nativeCreate(JNIEnv* /*env*/, jobject /*thiz*/) {
    auto* engine = new sense::NcnnFaceEngine();
    return static_cast<jlong>(reinterpret_cast<intptr_t>(engine));
}

JNIEXPORT jboolean JNICALL
Java_co_aospa_sense_vendor_NcnnFaceEngine_nativeInit(
    JNIEnv* env,
    jobject /*thiz*/,
    jlong handle,
    jobject asset_manager,
    jint num_threads) {

    auto* engine = FromHandle(handle);
    if (!engine || !asset_manager) {
        return JNI_FALSE;
    }
    AAssetManager* mgr = AAssetManager_fromJava(env, asset_manager);
    return engine->Init(mgr, static_cast<int>(num_threads)) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_co_aospa_sense_vendor_NcnnFaceEngine_nativeRelease(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jlong handle) {

    auto* engine = FromHandle(handle);
    if (engine) {
        engine->Release();
        delete engine;
    }
}

JNIEXPORT void JNICALL
Java_co_aospa_sense_vendor_NcnnFaceEngine_nativeSetDetectArea(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jlong handle,
    jint left,
    jint top,
    jint right,
    jint bottom) {

    auto* engine = FromHandle(handle);
    if (engine) {
        engine->SetDetectArea(left, top, right, bottom);
    }
}

JNIEXPORT jint JNICALL
Java_co_aospa_sense_vendor_NcnnFaceEngine_nativeExtractEmbedding(
    JNIEnv* env,
    jobject /*thiz*/,
    jlong handle,
    jbyteArray nv21_array,
    jint width,
    jint height,
    jint rotation_degrees,
    jboolean check_liveness,
    jboolean strict_quality,
    jfloat liveness_threshold,
    jboolean require_eyes,
    jfloat eye_threshold,
    jfloatArray out_embedding,
    jfloatArray out_meta) {

    auto* engine = FromHandle(handle);
    if (!engine || !nv21_array) {
        return sense::kStatusFailed;
    }

    jbyte* nv21_ptr = env->GetByteArrayElements(nv21_array, nullptr);
    if (!nv21_ptr) {
        return sense::kStatusFailed;
    }

    const sense::ExtractResult res = engine->ExtractEmbedding(
        reinterpret_cast<const uint8_t*>(nv21_ptr),
        static_cast<int>(width),
        static_cast<int>(height),
        static_cast<int>(rotation_degrees),
        check_liveness == JNI_TRUE,
        strict_quality == JNI_TRUE,
        static_cast<float>(liveness_threshold),
        require_eyes == JNI_TRUE,
        static_cast<float>(eye_threshold));

    env->ReleaseByteArrayElements(nv21_array, nv21_ptr, JNI_ABORT);

    if (out_meta && env->GetArrayLength(out_meta) >= 3) {
        const jfloat meta[3] = {
            res.liveness_score,
            res.is_fake ? 1.0f : 0.0f,
            res.is_low_quality ? 1.0f : 0.0f
        };
        env->SetFloatArrayRegion(out_meta, 0, 3, meta);
    }

    if (res.status_code == sense::kStatusOk && !res.embedding.empty() && out_embedding) {
        const jsize out_len = env->GetArrayLength(out_embedding);
        const jsize copy_len = std::min(out_len, static_cast<jsize>(res.embedding.size()));
        env->SetFloatArrayRegion(out_embedding, 0, copy_len, res.embedding.data());
    }

    return res.status_code;
}

} // extern "C"
