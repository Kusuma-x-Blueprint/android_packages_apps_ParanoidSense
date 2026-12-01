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
import android.content.res.AssetManager
import android.util.Log
import co.aospa.sense.util.Constants
import co.aospa.sense.util.Util

/**
 * Open-source NCNN-backed FaceEngine (SCRFD-500M-KPS + 5-point alignment + MobileFaceNet).
 */
class NcnnFaceEngine(
    private val embeddingDim: Int = DEFAULT_EMBEDDING_DIM,
    private val numThreads: Int = DEFAULT_NUM_THREADS
) : FaceEngine {

    private var nativeHandle: Long = 0L
    private val lock = Any()

    override fun init(context: Context): Boolean = synchronized(lock) {
        if (!nativeLibLoaded) {
            Log.e(TAG, "libparanoidsense_jni failed to load; cannot initialize NcnnFaceEngine")
            return false
        }
        if (nativeHandle != 0L) {
            return true
        }
        val handle = nativeCreate()
        if (handle == 0L) {
            Log.e(TAG, "Failed to allocate native NcnnFaceEngine")
            return false
        }
        val ok = nativeInit(handle, context.applicationContext.assets, numThreads)
        if (!ok) {
            nativeRelease(handle)
            Log.e(TAG, "nativeInit failed — verify models exist under assets/models/")
            return false
        }
        nativeHandle = handle
        if (Util.IS_DEBUG_LOGGING) Log.i(TAG, "NcnnFaceEngine initialized (threads=$numThreads)")
        true
    }

    override fun release() = synchronized(lock) {
        if (nativeHandle != 0L) {
            nativeRelease(nativeHandle)
            nativeHandle = 0L
        }
    }

    override fun setDetectArea(left: Int, top: Int, right: Int, bottom: Int) = synchronized(lock) {
        if (nativeHandle != 0L) {
            nativeSetDetectArea(nativeHandle, left, top, right, bottom)
        }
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
        if (nativeHandle == 0L) {
            return FaceEngine.Result(statusCode = Constants.MSG_UNLOCK_FAILED)
        }
        val embedding = FloatArray(embeddingDim)
        val meta = FloatArray(3)
        val status = nativeExtractEmbedding(
            nativeHandle,
            nv21,
            width,
            height,
            rotationDegrees,
            checkLiveness,
            strictQuality,
            livenessThreshold,
            requireEyes,
            eyeThreshold,
            embedding,
            meta
        )
        FaceEngine.Result(
            statusCode = status,
            embedding = if (status == 0) embedding else null,
            livenessScore = meta[0],
            isFake = meta[1] >= 0.5f,
            isLowQuality = meta[2] >= 0.5f
        )
    }

    private external fun nativeCreate(): Long
    private external fun nativeInit(handle: Long, assetManager: AssetManager, numThreads: Int): Boolean
    private external fun nativeRelease(handle: Long)
    private external fun nativeSetDetectArea(handle: Long, left: Int, top: Int, right: Int, bottom: Int)
    private external fun nativeExtractEmbedding(
        handle: Long,
        nv21: ByteArray,
        width: Int,
        height: Int,
        rotationDegrees: Int,
        checkLiveness: Boolean,
        strictQuality: Boolean,
        livenessThreshold: Float,
        requireEyes: Boolean,
        eyeThreshold: Float,
        outEmbedding: FloatArray,
        outMeta: FloatArray
    ): Int

    companion object {
        private const val TAG = "NcnnFaceEngine"
        private const val DEFAULT_EMBEDDING_DIM = 128
        private const val DEFAULT_NUM_THREADS = 4

        private val nativeLibLoaded: Boolean = try {
            System.loadLibrary("paranoidsense_jni")
            true
        } catch (e: UnsatisfiedLinkError) {
            Log.e(TAG, "Unable to load libparanoidsense_jni", e)
            false
        }
    }
}
