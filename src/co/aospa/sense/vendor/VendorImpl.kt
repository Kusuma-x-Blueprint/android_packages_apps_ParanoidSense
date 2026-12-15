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
import android.os.SystemClock
import android.os.SystemProperties
import android.util.Log
import co.aospa.sense.util.Constants
import co.aospa.sense.util.Util

/**
 * In-tree open-source Vendor implementation that manages the FaceEngine
 * lifecycle, multi-sample enrollment, cosine-similarity matching, and
 * AES-GCM encrypted TemplateStore persistence.
 */
class VendorImpl @JvmOverloads constructor(
    context: Context,
    private val engine: FaceEngine = TfliteFaceEngine(),
    private val templateStore: TemplateStore = TemplateStore(context)
) : Vendor() {

    private val appContext: Context = context.applicationContext
    private val stateLock = Any()

    private var initialized = false
    @Volatile
    private var requireEyes = true
    private val pendingEnrollEmbeddings = ArrayList<FloatArray>(TARGET_ENROLL_SAMPLES)
    private var lastEnrollSampleTimeMs = 0L
    private var enrolledTemplates: Map<Int, List<FloatArray>> = emptyMap()

    override fun init() {
        synchronized(stateLock) {
            if (initialized) {
                if (Util.IS_DEBUG_LOGGING) Log.d(TAG, "Already initialized, ignoring")
                return
            }
            if (Util.IS_DEBUG_LOGGING) Log.i(TAG, "init start")
            initialized = engine.init(appContext)
            if (Util.IS_DEBUG_LOGGING) Log.i(TAG, "init end, initialized=$initialized")
        }
    }

    override fun release() {
        synchronized(stateLock) {
            if (!initialized) {
                return
            }
            if (Util.IS_DEBUG_LOGGING) Log.i(TAG, "release")
            pendingEnrollEmbeddings.clear()
            enrolledTemplates = emptyMap()
            engine.release()
            initialized = false
        }
    }

    override fun setDetectArea(left: Int, top: Int, right: Int, bottom: Int) {
        synchronized(stateLock) {
            if (!initialized) {
                init()
            }
            engine.setDetectArea(left, top, right, bottom)
        }
    }

    override fun saveFeatureStart() {
        synchronized(stateLock) {
            if (!initialized) {
                init()
            }
            pendingEnrollEmbeddings.clear()
            lastEnrollSampleTimeMs = 0L
            if (Util.IS_DEBUG_LOGGING) Log.d(TAG, "saveFeatureStart")
        }
    }

    override fun saveFeature(
        data: ByteArray?,
        width: Int,
        height: Int,
        angle: Int,
        isLive: Boolean,
        savedFeature: ByteArray?,
        image: ByteArray?,
        faceIdOut: IntArray?
    ): Int {
        if (data == null || width <= 0 || height <= 0) {
            return Constants.MSG_UNLOCK_FAILED
        }
        synchronized(stateLock) {
            if (!initialized) {
                init()
                if (!initialized) return Constants.MSG_UNLOCK_FAILED
            }

            val result = engine.extractEmbedding(
                nv21 = data,
                width = width,
                height = height,
                rotationDegrees = angle,
                checkLiveness = isLive,
                strictQuality = true,
                livenessThreshold = getLivenessThreshold()
            )
            if (result.statusCode != RESULT_OK || result.embedding == null) {
                return result.statusCode
            }

            val normalized = TemplateStore.l2Normalize(result.embedding)
            val nowMs = SystemClock.elapsedRealtime()
            if (pendingEnrollEmbeddings.isNotEmpty()) {
                val simToLast = TemplateStore.cosineSimilarity(
                    normalized,
                    pendingEnrollEmbeddings[pendingEnrollEmbeddings.lastIndex]
                )
                val elapsedMs = nowMs - lastEnrollSampleTimeMs
                if (elapsedMs < MIN_ENROLL_SAMPLE_INTERVAL_MS &&
                    simToLast >= MAX_REDUNDANT_SAMPLE_SIMILARITY
                ) {
                    return Constants.MSG_UNLOCK_KEEP
                }
            }

            pendingEnrollEmbeddings.add(normalized)
            lastEnrollSampleTimeMs = nowMs
            if (pendingEnrollEmbeddings.size < TARGET_ENROLL_SAMPLES) {
                return Constants.MSG_UNLOCK_KEEP
            }

            val saved = templateStore.saveEmbeddings(DEFAULT_FACE_ID, pendingEnrollEmbeddings)
            pendingEnrollEmbeddings.clear()
            if (!saved) {
                return Constants.MSG_UNLOCK_FAILED
            }
            if (faceIdOut != null && faceIdOut.isNotEmpty()) {
                faceIdOut[0] = DEFAULT_FACE_ID
            }
            return RESULT_OK
        }
    }

    override fun saveFeatureStop() {
        synchronized(stateLock) {
            pendingEnrollEmbeddings.clear()
            if (Util.IS_DEBUG_LOGGING) Log.d(TAG, "saveFeatureStop")
        }
    }

    override fun compareStart() {
        synchronized(stateLock) {
            if (!initialized) {
                init()
            }
            enrolledTemplates = templateStore.loadAllEmbeddings()
            if (Util.IS_DEBUG_LOGGING) {
                Log.d(TAG, "compareStart, loaded ${enrolledTemplates.size} template(s)")
            }
        }
    }

    override fun compare(
        data: ByteArray?,
        width: Int,
        height: Int,
        angle: Int,
        isLive: Boolean,
        flag: Boolean,
        imageDataOut: IntArray?
    ): Int {
        if (data == null || width <= 0 || height <= 0) {
            return Constants.MSG_UNLOCK_FAILED
        }
        synchronized(stateLock) {
            if (!initialized) {
                init()
                if (!initialized) return Constants.MSG_UNLOCK_FAILED
            }
            if (enrolledTemplates.isEmpty()) {
                enrolledTemplates = templateStore.loadAllEmbeddings()
                if (enrolledTemplates.isEmpty()) {
                    return Constants.MSG_UNLOCK_FAILED
                }
            }

            val result = engine.extractEmbedding(
                nv21 = data,
                width = width,
                height = height,
                rotationDegrees = angle,
                checkLiveness = isLive,
                strictQuality = false,
                livenessThreshold = getLivenessThreshold(),
                requireEyes = requireEyes,
                eyeThreshold = getEyeThreshold()
            )
            if (result.statusCode != RESULT_OK || result.embedding == null) {
                populateDebugMetrics(imageDataOut, result, -1.0f)
                return result.statusCode
            }

            if (isLive && result.isFake) {
                populateDebugMetrics(imageDataOut, result, -1.0f)
                return Constants.MSG_UNLOCK_FAILED
            }

            val probe = TemplateStore.l2Normalize(result.embedding)
            var bestScore = -1.0f
            for (embeddings in enrolledTemplates.values) {
                for (stored in embeddings) {
                    val score = TemplateStore.cosineSimilarity(probe, stored)
                    if (score > bestScore) {
                        bestScore = score
                    }
                }
            }

            populateDebugMetrics(imageDataOut, result, bestScore)
            return if (bestScore >= getSimilarityThreshold()) RESULT_OK else Constants.MSG_UNLOCK_FAILED
        }
    }

    override fun compareStop() {
        synchronized(stateLock) {
            enrolledTemplates = emptyMap()
            if (Util.IS_DEBUG_LOGGING) Log.d(TAG, "compareStop")
        }
    }

    override fun deleteFeature(faceId: Int) {
        synchronized(stateLock) {
            val deleted = templateStore.deleteTemplate(faceId)
            if (!deleted && faceId > 0) {
                // SenseService passes 1-based faceId in one overwrite path and 0-based in others.
                templateStore.deleteTemplate(faceId - 1)
            }
            enrolledTemplates = emptyMap()
        }
    }

    override fun getFeatureCount(): Int {
        return templateStore.getTemplateCount()
    }

    override fun setRequireEyes(enable: Boolean) {
        requireEyes = enable
        if (Util.IS_DEBUG_LOGGING) Log.d(TAG, "setRequireEyes=$enable")
    }

    private fun populateDebugMetrics(
        imageDataOut: IntArray?,
        result: FaceEngine.Result,
        compareScore: Float
    ) {
        if (imageDataOut == null || imageDataOut.size < 4) return
        imageDataOut[0] = if (result.isFake) 1 else 0
        imageDataOut[1] = if (result.isLowQuality) 1 else 0
        imageDataOut[2] = (compareScore * 100.0f).toInt()
        imageDataOut[3] = (result.livenessScore * 100.0f).toInt()
    }

    private fun getSimilarityThreshold(): Float {
        return readFloatProperty(PROP_SIMILARITY_THRESHOLD, DEFAULT_SIMILARITY_THRESHOLD)
    }

    private fun getLivenessThreshold(): Float {
        return readFloatProperty(PROP_LIVENESS_THRESHOLD, DEFAULT_LIVENESS_THRESHOLD)
    }

    private fun getEyeThreshold(): Float {
        return readFloatProperty(PROP_EYE_THRESHOLD, DEFAULT_EYE_THRESHOLD)
    }

    private fun readFloatProperty(key: String, defaultValue: Float): Float {
        val raw = SystemProperties.get(key, "")
        return if (raw.isNullOrBlank()) {
            defaultValue
        } else {
            raw.toFloatOrNull() ?: defaultValue
        }
    }

    companion object {
        private const val TAG = "VendorImpl"
        private const val RESULT_OK = 0
        private const val DEFAULT_FACE_ID = 0
        private const val TARGET_ENROLL_SAMPLES = 5
        private const val MIN_ENROLL_SAMPLE_INTERVAL_MS = 250L
        private const val MAX_REDUNDANT_SAMPLE_SIMILARITY = 0.96f
        private const val DEFAULT_SIMILARITY_THRESHOLD = 0.42f
        private const val DEFAULT_LIVENESS_THRESHOLD = 0.65f
        private const val DEFAULT_EYE_THRESHOLD = 0.30f
        private const val PROP_SIMILARITY_THRESHOLD = "persist.sys.sense.similarity_threshold"
        private const val PROP_LIVENESS_THRESHOLD = "persist.sys.sense.liveness_threshold"
        private const val PROP_EYE_THRESHOLD = "persist.sys.sense.eye_threshold"
    }
}
