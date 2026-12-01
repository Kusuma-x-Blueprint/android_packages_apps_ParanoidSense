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

/**
 * Abstraction for the underlying face detection, alignment, liveness,
 * and embedding extraction engine.
 */
interface FaceEngine {

    data class Result(
        val statusCode: Int,
        val embedding: FloatArray? = null,
        val livenessScore: Float = 0.0f,
        val isFake: Boolean = false,
        val isLowQuality: Boolean = false
    )

    fun init(context: Context): Boolean
    fun release()
    fun setDetectArea(left: Int, top: Int, right: Int, bottom: Int)
    fun extractEmbedding(
        nv21: ByteArray,
        width: Int,
        height: Int,
        rotationDegrees: Int,
        checkLiveness: Boolean,
        strictQuality: Boolean = false,
        livenessThreshold: Float = 0.65f,
        requireEyes: Boolean = false,
        eyeThreshold: Float = 0.19f
    ): Result
}
