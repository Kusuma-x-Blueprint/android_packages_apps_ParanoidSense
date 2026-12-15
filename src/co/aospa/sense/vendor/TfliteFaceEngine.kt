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

package co.aospa.sense.vendor

import android.content.Context
import android.util.Log
import co.aospa.sense.util.Constants
import co.aospa.sense.util.Util
import co.aospa.sense.vendor.tflite.FaceQualityChecker
import co.aospa.sense.vendor.tflite.ImagePreprocessor
import co.aospa.sense.vendor.tflite.IrisEyeDetector
import co.aospa.sense.vendor.tflite.MiniFasNetLiveness
import co.aospa.sense.vendor.tflite.QualityResult
import co.aospa.sense.vendor.tflite.SFaceRecognizer
import co.aospa.sense.vendor.tflite.YuNetDetector

/**
 * Pure-Kotlin FaceEngine backed by AOSP in-tree TensorFlow Lite
 * (tensorflowlite_java / libtensorflowlite_jni), coordinating:
 * YuNet -> Quality Gates -> MiniFASNetV2 -> MediaPipe iris_landmark -> SFace.
 */
class TfliteFaceEngine(
    private val embeddingDim: Int = DEFAULT_EMBEDDING_DIM,
    private val numThreads: Int = DEFAULT_NUM_THREADS
) : FaceEngine {

    private val lock = Any()
    private val preprocessor = ImagePreprocessor()
    private val qualityChecker = FaceQualityChecker()

    private var initialized = false
    private var detector: YuNetDetector? = null
    private var recognizer: SFaceRecognizer? = null
    private var liveness: MiniFasNetLiveness? = null
    private var eyeDetector: IrisEyeDetector? = null

    override fun init(context: Context): Boolean = synchronized(lock) {
        if (initialized) return true

        val assets = context.applicationContext.assets
        try {
            detector = YuNetDetector(assets, numThreads)
            recognizer = SFaceRecognizer(assets, embeddingDim, numThreads)
        } catch (t: Throwable) {
            Log.e(TAG, "Failed to load required TFLite detector/recognition models", t)
            releaseLocked()
            return false
        }

        liveness = runCatching { MiniFasNetLiveness(assets, numThreads) }
            .onFailure { Log.w(TAG, "MiniFASNetV2 not loaded; running without FAS", it) }
            .getOrNull()

        eyeDetector = runCatching { IrisEyeDetector(assets, numThreads) }
            .onFailure { Log.w(TAG, "Iris landmark model not loaded; require-eyes disabled", it) }
            .getOrNull()

        initialized = true
        if (Util.IS_DEBUG_LOGGING) {
            Log.i(
                TAG,
                "TfliteFaceEngine initialized (threads=$numThreads, " +
                    "liveness=${liveness != null}, eyes=${eyeDetector != null})"
            )
        }
        true
    }

    override fun release() = synchronized(lock) {
        releaseLocked()
    }

    override fun setDetectArea(left: Int, top: Int, right: Int, bottom: Int) {
        // Framing checks use normalized upright frame bounds.
    }

    override fun extractEmbedding(
        nv21: ByteArray,
        width: Int,
        height: Int,
        rotationDegrees: Int,
        checkLiveness: Boolean,
        strictQuality: Boolean,
        livenessThreshold: Float,
        requireEyes: Boolean,
        eyeThreshold: Float
    ): FaceEngine.Result = synchronized(lock) {
        val det = detector
        val rec = recognizer
        if (!initialized || det == null || rec == null || width <= 0 || height <= 0) {
            return FaceEngine.Result(statusCode = Constants.MSG_UNLOCK_FAILED)
        }

        // 1. Decode NV21 and rotate to upright RGB24
        val frame = preprocessor.decodeUpright(nv21, width, height, rotationDegrees)

        // 2. Detect faces & 5-point landmarks, then validate framing/pose
        val faces = det.detect(frame)
        when (val framing = qualityChecker.checkDetections(faces, frame, strictQuality)) {
            is QualityResult.Reject -> return FaceEngine.Result(
                statusCode = framing.statusCode,
                isLowQuality = framing.isLowQuality
            )
            QualityResult.Pass -> Unit
        }
        val face = faces[0]

        // 3. Align to 112x112 RGB and validate lighting/sharpness
        val aligned112 = preprocessor.alignFace112(frame, face.landmarks)
        when (val quality = qualityChecker.checkImageQuality(aligned112, strictQuality)) {
            is QualityResult.Reject -> return FaceEngine.Result(
                statusCode = quality.statusCode,
                isLowQuality = quality.isLowQuality
            )
            QualityResult.Pass -> Unit
        }

        // 4. Passive anti-spoofing (MiniFASNetV2)
        val liveScore = if (checkLiveness && liveness != null) {
            val score = liveness!!.livenessScore(frame, face.box)
            if (score < livenessThreshold) {
                return FaceEngine.Result(
                    statusCode = Constants.MSG_UNLOCK_FAILED,
                    isFake = true,
                    livenessScore = score
                )
            }
            score
        } else {
            1.0f
        }

        // 5. Require open eyes (MediaPipe iris_landmark EAR)
        if (requireEyes && eyeDetector != null && eyeThreshold > 0f) {
            val ear = eyeDetector!!.eyeAspectRatio(frame, face.landmarks)
            if (ear < eyeThreshold) {
                return FaceEngine.Result(
                    statusCode = Constants.MSG_UNLOCK_EYES_CLOSED,
                    livenessScore = liveScore
                )
            }
        }

        // 6. Extract L2-normalized SFace embedding
        val embedding = rec.extractEmbedding(aligned112)
        FaceEngine.Result(
            statusCode = 0,
            embedding = embedding,
            livenessScore = liveScore
        )
    }

    private fun releaseLocked() {
        detector?.close()
        recognizer?.close()
        liveness?.close()
        eyeDetector?.close()
        detector = null
        recognizer = null
        liveness = null
        eyeDetector = null
        preprocessor.release()
        initialized = false
        if (Util.IS_DEBUG_LOGGING) Log.i(TAG, "TfliteFaceEngine released")
    }

    companion object {
        private const val TAG = "TfliteFaceEngine"
        private const val DEFAULT_EMBEDDING_DIM = 128
        private const val DEFAULT_NUM_THREADS = 4
    }
}
