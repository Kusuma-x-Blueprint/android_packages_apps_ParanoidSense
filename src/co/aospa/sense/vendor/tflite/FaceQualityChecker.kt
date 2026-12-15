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
        if (faces.size > 1 && faces[1].box.area > SECONDARY_FACE_AREA_RATIO * faces[0].box.area) {
            return QualityResult.Reject(Constants.MSG_UNLOCK_FACE_MULTI)
        }

        val (box, landmarks) = faces[0]
        val minDim = min(frame.width, frame.height).toFloat()
        val minFaceRatio = if (strict) MIN_FACE_RATIO_ENROLL else MIN_FACE_RATIO_UNLOCK

        if (box.width < minFaceRatio * minDim || box.height < minFaceRatio * minDim) {
            return QualityResult.Reject(Constants.MSG_UNLOCK_FACE_SCALE_TOO_SMALL)
        }
        if (box.width > MAX_FACE_RATIO * frame.width || box.height > MAX_FACE_RATIO * frame.height) {
            return QualityResult.Reject(Constants.MSG_UNLOCK_FACE_SCALE_TOO_LARGE)
        }

        val edgeResult = if (strict) checkBoxMargins(box, frame) else checkLandmarkBounds(landmarks, frame)
        if (edgeResult !is QualityResult.Pass) {
            return edgeResult
        }

        if (landmarks.horizontalEyeDistance < MIN_EYE_DISTANCE_PX) {
            return QualityResult.Reject(Constants.MSG_UNLOCK_FACE_SCALE_TOO_SMALL)
        }
        val maxYaw = if (strict) MAX_YAW_RATIO_ENROLL else MAX_YAW_RATIO_UNLOCK
        if (landmarks.yawRatio > maxYaw) {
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
        if (meanLuma < MIN_LUMA) {
            return QualityResult.Reject(Constants.MSG_UNLOCK_DARKLIGHT, isLowQuality = true)
        }
        if (meanLuma > MAX_LUMA) {
            return QualityResult.Reject(Constants.MSG_UNLOCK_HIGHLIGHT, isLowQuality = true)
        }

        val leftMean = if (leftCnt > 0) (leftSum / leftCnt).toFloat() else meanLuma
        val rightMean = if (rightCnt > 0) (rightSum / rightCnt).toFloat() else meanLuma
        if (strict && abs(leftMean - rightMean) > MAX_HALF_SHADOW_DIFF) {
            return QualityResult.Reject(Constants.MSG_UNLOCK_HALF_SHADOW, isLowQuality = true)
        }

        val minSharpness = if (strict) MIN_SHARPNESS_ENROLL else MIN_SHARPNESS_UNLOCK
        if (computeLaplacianVariance(size) < minSharpness) {
            val code = if (strict) Constants.MSG_UNLOCK_FACE_BLUR else Constants.MSG_UNLOCK_FACE_QUALITY
            return QualityResult.Reject(code, isLowQuality = true)
        }

        return QualityResult.Pass
    }

    private fun checkBoxMargins(box: FaceBox, frame: RgbFrame): QualityResult {
        val edgeX = ENROLL_EDGE_MARGIN_RATIO * frame.width
        val edgeY = ENROLL_EDGE_MARGIN_RATIO * frame.height
        return when {
            box.left < edgeX -> QualityResult.Reject(Constants.MSG_UNLOCK_FACE_OFFSET_LEFT)
            box.top < edgeY -> QualityResult.Reject(Constants.MSG_UNLOCK_FACE_OFFSET_TOP)
            box.right > frame.width - edgeX -> QualityResult.Reject(Constants.MSG_UNLOCK_FACE_OFFSET_RIGHT)
            box.bottom > frame.height - edgeY -> QualityResult.Reject(Constants.MSG_UNLOCK_FACE_OFFSET_BOTTOM)
            else -> QualityResult.Pass
        }
    }

    private fun checkLandmarkBounds(landmarks: FaceLandmarks, frame: RgbFrame): QualityResult {
        return when {
            landmarks.minX < 0f -> QualityResult.Reject(Constants.MSG_UNLOCK_FACE_OFFSET_LEFT)
            landmarks.minY < 0f -> QualityResult.Reject(Constants.MSG_UNLOCK_FACE_OFFSET_TOP)
            landmarks.maxX > frame.width -> QualityResult.Reject(Constants.MSG_UNLOCK_FACE_OFFSET_RIGHT)
            landmarks.maxY > frame.height -> QualityResult.Reject(Constants.MSG_UNLOCK_FACE_OFFSET_BOTTOM)
            else -> QualityResult.Pass
        }
    }

    private fun computeLaplacianVariance(size: Int): Float {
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
        if (lapCnt == 0) return 0f
        val meanLap = lapSum / lapCnt
        return (lapSqSum / lapCnt - meanLap * meanLap).toFloat()
    }

    companion object {
        private const val SECONDARY_FACE_AREA_RATIO = 0.35f
        private const val MIN_FACE_RATIO_ENROLL = 0.22f
        private const val MIN_FACE_RATIO_UNLOCK = 0.16f
        private const val MAX_FACE_RATIO = 0.85f
        private const val ENROLL_EDGE_MARGIN_RATIO = 0.02f
        private const val MIN_EYE_DISTANCE_PX = 10f
        private const val MAX_YAW_RATIO_ENROLL = 0.35f
        private const val MAX_YAW_RATIO_UNLOCK = 0.45f

        private const val MIN_LUMA = 32f
        private const val MAX_LUMA = 235f
        private const val MAX_HALF_SHADOW_DIFF = 55f
        private const val MIN_SHARPNESS_ENROLL = 35f
        private const val MIN_SHARPNESS_UNLOCK = 18f
    }
}
