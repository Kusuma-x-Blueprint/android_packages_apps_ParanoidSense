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

import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

internal enum class ChannelOrder {
    RGB,
    BGR
}

internal data class Point2f(val x: Float, val y: Float)

internal data class CropRect(
    val left: Int,
    val top: Int,
    val width: Int,
    val height: Int
) {
    companion object {
        fun clampedCentered(
            centerX: Float,
            centerY: Float,
            cropWidth: Float,
            cropHeight: Float,
            frameWidth: Int,
            frameHeight: Int
        ): CropRect {
            var x1 = (centerX - 0.5f * cropWidth).toInt()
            var y1 = (centerY - 0.5f * cropHeight).toInt()
            var x2 = (centerX + 0.5f * cropWidth).toInt()
            var y2 = (centerY + 0.5f * cropHeight).toInt()
            if (x1 < 0) { x2 -= x1; x1 = 0 }
            if (y1 < 0) { y2 -= y1; y1 = 0 }
            if (x2 > frameWidth) { x1 -= (x2 - frameWidth); x2 = frameWidth }
            if (y2 > frameHeight) { y1 -= (y2 - frameHeight); y2 = frameHeight }

            val clampedX = x1.coerceIn(0, frameWidth - 1)
            val clampedY = y1.coerceIn(0, frameHeight - 1)
            return CropRect(
                left = clampedX,
                top = clampedY,
                width = (x2 - clampedX).coerceIn(1, frameWidth - clampedX),
                height = (y2 - clampedY).coerceIn(1, frameHeight - clampedY)
            )
        }
    }
}

internal data class FaceBox(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val score: Float
) {
    val width: Float get() = max(0f, right - left)
    val height: Float get() = max(0f, bottom - top)
    val area: Float get() = width * height
    val centerX: Float get() = 0.5f * (left + right)
    val centerY: Float get() = 0.5f * (top + bottom)

    fun scaled(factor: Float): FaceBox = FaceBox(
        left = left * factor,
        top = top * factor,
        right = right * factor,
        bottom = bottom * factor,
        score = score
    )

    fun iou(other: FaceBox): Float {
        val xx1 = max(left, other.left)
        val yy1 = max(top, other.top)
        val xx2 = min(right, other.right)
        val yy2 = min(bottom, other.bottom)
        val inter = max(0f, xx2 - xx1) * max(0f, yy2 - yy1)
        if (inter <= 0f) return 0f
        val denom = area + other.area - inter
        return if (denom > 0f) inter / denom else 0f
    }
}

internal data class FaceLandmarks(
    val leftEye: Point2f,
    val rightEye: Point2f,
    val nose: Point2f,
    val leftMouth: Point2f,
    val rightMouth: Point2f
) {
    val interOcularDistance: Float
        get() = hypot((rightEye.x - leftEye.x).toDouble(), (rightEye.y - leftEye.y).toDouble()).toFloat()

    val horizontalEyeDistance: Float
        get() = abs(rightEye.x - leftEye.x)

    val yawRatio: Float
        get() {
            val eyeDist = horizontalEyeDistance
            if (eyeDist < 1e-3f) return 1f
            return abs(nose.x - 0.5f * (leftEye.x + rightEye.x)) / eyeDist
        }

    val minX: Float get() = minOf(leftEye.x, rightEye.x, nose.x, leftMouth.x, rightMouth.x)
    val maxX: Float get() = maxOf(leftEye.x, rightEye.x, nose.x, leftMouth.x, rightMouth.x)
    val minY: Float get() = minOf(leftEye.y, rightEye.y, nose.y, leftMouth.y, rightMouth.y)
    val maxY: Float get() = maxOf(leftEye.y, rightEye.y, nose.y, leftMouth.y, rightMouth.y)

    fun scaled(factor: Float): FaceLandmarks = FaceLandmarks(
        leftEye = Point2f(leftEye.x * factor, leftEye.y * factor),
        rightEye = Point2f(rightEye.x * factor, rightEye.y * factor),
        nose = Point2f(nose.x * factor, nose.y * factor),
        leftMouth = Point2f(leftMouth.x * factor, leftMouth.y * factor),
        rightMouth = Point2f(rightMouth.x * factor, rightMouth.y * factor)
    )

    fun copyToArray(out: FloatArray) {
        out[0] = leftEye.x
        out[1] = leftEye.y
        out[2] = rightEye.x
        out[3] = rightEye.y
        out[4] = nose.x
        out[5] = nose.y
        out[6] = leftMouth.x
        out[7] = leftMouth.y
        out[8] = rightMouth.x
        out[9] = rightMouth.y
    }
}

internal data class DetectedFace(
    val box: FaceBox,
    val landmarks: FaceLandmarks
)

internal class RgbFrame(
    val pixels: ByteArray,
    val width: Int,
    val height: Int
)

internal sealed interface QualityResult {
    data object Pass : QualityResult
    data class Reject(val statusCode: Int, val isLowQuality: Boolean = false) : QualityResult
}
