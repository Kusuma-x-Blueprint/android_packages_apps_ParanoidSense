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

package co.aospa.sense.vendor.tflite

import co.aospa.sense.util.Constants
import kotlin.math.abs
import kotlin.math.min

/**
 * Geometric framing, head pose, lighting, and sharpness quality gates for
 * enrollment (strict) and authentication (relaxed).
 */
internal class FaceQualityChecker {

    private val grayScratch = FloatArray(ImagePreprocessor.ALIGNED_SIZE * ImagePreprocessor.ALIGNED_SIZE)

    fun checkDetections(
        faces: List<DetectedFace>,
        frame: RgbFrame,
        strict: Boolean
    ): QualityResult {
        if (faces.isEmpty()) {
            return QualityResult.Reject(Constants.MSG_UNLOCK_FACE_NOT_FOUND)
        }
        if (faces.size > 1 && faces[1].box.area > 0.35f * faces[0].box.area) {
            return QualityResult.Reject(Constants.MSG_UNLOCK_FACE_MULTI)
        }

        val (box, landmarks) = faces[0]
        val minDim = min(frame.width, frame.height).toFloat()
        val minFaceRatio = if (strict) 0.22f else 0.16f
        val maxFaceRatio = 0.85f

        if (box.width < minFaceRatio * minDim || box.height < minFaceRatio * minDim) {
            return QualityResult.Reject(Constants.MSG_UNLOCK_FACE_SCALE_TOO_SMALL)
        }
        if (box.width > maxFaceRatio * frame.width || box.height > maxFaceRatio * frame.height) {
            return QualityResult.Reject(Constants.MSG_UNLOCK_FACE_SCALE_TOO_LARGE)
        }

        if (strict) {
            val edgeX = 0.02f * frame.width
            val edgeY = 0.02f * frame.height
            when {
                box.left < edgeX -> return QualityResult.Reject(Constants.MSG_UNLOCK_FACE_OFFSET_LEFT)
                box.top < edgeY -> return QualityResult.Reject(Constants.MSG_UNLOCK_FACE_NOT_COMPLETE)
                box.right > frame.width - edgeX -> return QualityResult.Reject(Constants.MSG_UNLOCK_FACE_OFFSET_RIGHT)
                box.bottom > frame.height - edgeY -> return QualityResult.Reject(Constants.MSG_UNLOCK_FACE_NOT_COMPLETE)
            }
        } else {
            when {
                landmarks.minX < 0f -> return QualityResult.Reject(Constants.MSG_UNLOCK_FACE_OFFSET_LEFT)
                landmarks.minY < 0f -> return QualityResult.Reject(Constants.MSG_UNLOCK_FACE_NOT_COMPLETE)
                landmarks.maxX > frame.width -> return QualityResult.Reject(Constants.MSG_UNLOCK_FACE_OFFSET_RIGHT)
                landmarks.maxY > frame.height -> return QualityResult.Reject(Constants.MSG_UNLOCK_FACE_NOT_COMPLETE)
            }
        }

        if (landmarks.horizontalEyeDistance < 10f) {
            return QualityResult.Reject(Constants.MSG_UNLOCK_FACE_SCALE_TOO_SMALL)
        }
        if (landmarks.yawRatio > (if (strict) 0.35f else 0.45f)) {
            return QualityResult.Reject(Constants.MSG_UNLOCK_FACE_ROTATED_LEFT)
        }

        return QualityResult.Pass
    }

    fun checkImageQuality(aligned112: RgbFrame, strict: Boolean): QualityResult {
        val size = aligned112.width
        val pixels = aligned112.pixels
        var totalSum = 0.0
        var leftSum = 0.0
        var rightSum = 0.0
        var leftCnt = 0
        var rightCnt = 0

        for (y in 0 until size) {
            for (x in 0 until size) {
                val idx = (y * size + x) * 3
                val r = pixels[idx].toInt() and 0xFF
                val g = pixels[idx + 1].toInt() and 0xFF
                val b = pixels[idx + 2].toInt() and 0xFF
                val luma = 0.299f * r + 0.587f * g + 0.114f * b
                grayScratch[y * size + x] = luma
                totalSum += luma
                if (x < size / 2) {
                    leftSum += luma
                    leftCnt++
                } else {
                    rightSum += luma
                    rightCnt++
                }
            }
        }

        val meanLuma = (totalSum / (size * size)).toFloat()
        if (meanLuma < 32f) {
            return QualityResult.Reject(Constants.MSG_UNLOCK_DARKLIGHT, isLowQuality = true)
        }
        if (meanLuma > 235f) {
            return QualityResult.Reject(Constants.MSG_UNLOCK_HIGHLIGHT, isLowQuality = true)
        }

        val leftMean = if (leftCnt > 0) (leftSum / leftCnt).toFloat() else meanLuma
        val rightMean = if (rightCnt > 0) (rightSum / rightCnt).toFloat() else meanLuma
        if (strict && abs(leftMean - rightMean) > 55f) {
            return QualityResult.Reject(Constants.MSG_UNLOCK_HALF_SHADOW, isLowQuality = true)
        }

        var lapSum = 0.0
        var lapSqSum = 0.0
        var lapCnt = 0
        for (y in 1 until size - 1) {
            for (x in 1 until size - 1) {
                val c = grayScratch[y * size + x]
                val lap = grayScratch[(y - 1) * size + x] +
                    grayScratch[(y + 1) * size + x] +
                    grayScratch[y * size + (x - 1)] +
                    grayScratch[y * size + (x + 1)] - 4f * c
                lapSum += lap
                lapSqSum += lap.toDouble() * lap.toDouble()
                lapCnt++
            }
        }
        val lapVar = if (lapCnt > 0) {
            val meanLap = lapSum / lapCnt
            (lapSqSum / lapCnt - meanLap * meanLap).toFloat()
        } else {
            0f
        }
        if (lapVar < (if (strict) 35f else 18f)) {
            return QualityResult.Reject(Constants.MSG_UNLOCK_FACE_BLUR, isLowQuality = true)
        }

        return QualityResult.Pass
    }
}
