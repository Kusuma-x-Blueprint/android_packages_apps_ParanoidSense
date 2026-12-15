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

import android.content.res.AssetManager
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sqrt

internal class IrisEyeDetector(
    assets: AssetManager,
    numThreads: Int
) : TfliteModel(assets, MODEL_ASSET, numThreads) {

    private val inputArray = FloatArray(INPUT_SIZE * INPUT_SIZE * 3)
    private val inputBuf = DirectFloatBuffer(INPUT_SIZE * INPUT_SIZE * 3)
    private val contoursBuf = DirectFloatBuffer(EYE_CONTOUR_POINTS * 3)
    private val irisBuf = DirectFloatBuffer(IRIS_POINTS * 3)
    private val contours = FloatArray(EYE_CONTOUR_POINTS * 3)
    private val outputMap: Map<Int, Any> = buildMap(2) {
        put(0, contoursBuf.byteBuffer)
        if (interpreter.outputTensorCount > 1) {
            put(1, irisBuf.byteBuffer)
        }
    }

    fun eyeAspectRatio(frame: RgbFrame, landmarks: FaceLandmarks): Float {
        val iod = landmarks.interOcularDistance
        if (iod < MIN_IOD_PX) return 1.0f

        val side = max(MIN_CROP_SIDE_PX, (iod * CROP_IOD_SCALE).roundToInt()).toFloat()
        val leftEar = singleEyeEar(frame, landmarks.leftEye, side, flipHorizontal = false)
        val rightEar = singleEyeEar(frame, landmarks.rightEye, side, flipHorizontal = true)
        if (leftEar < 0f || rightEar < 0f) return 1.0f
        return 0.5f * (leftEar + rightEar)
    }

    private fun singleEyeEar(
        frame: RgbFrame,
        center: Point2f,
        side: Float,
        flipHorizontal: Boolean
    ): Float {
        val roi = CropRect.clampedCentered(
            centerX = center.x,
            centerY = center.y,
            cropWidth = side,
            cropHeight = side,
            frameWidth = frame.width,
            frameHeight = frame.height
        )

        ImagePreprocessor.resizeRoiToFloatNhwc(
            frame = frame,
            roi = roi,
            dstW = INPUT_SIZE,
            dstH = INPUT_SIZE,
            dstStrideW = INPUT_SIZE,
            channelOrder = ChannelOrder.RGB,
            flipHorizontal = flipHorizontal,
            scale = 1f / 255f,
            outArray = inputArray
        )
        inputBuf.writeAll(inputArray)
        contoursBuf.clearForOutput()
        irisBuf.clearForOutput()

        interpreter.runForMultipleInputsOutputs(arrayOf(inputBuf.byteBuffer), outputMap)
        contoursBuf.readAll(contours)

        val horizontalSpan = pointDistance(EYE_OUTER_CORNER, EYE_INNER_CORNER)
        if (horizontalSpan < 1e-3f) return -1f
        val verticalSum =
            pointDistance(UPPER_EYELID_OUTER, LOWER_EYELID_OUTER) +
                pointDistance(UPPER_EYELID_CENTER_OUTER, LOWER_EYELID_CENTER) +
                pointDistance(UPPER_EYELID_CENTER_INNER, LOWER_EYELID_CENTER) +
                pointDistance(UPPER_EYELID_INNER, LOWER_EYELID_INNER)
        return verticalSum / (4f * horizontalSpan)
    }

    private fun pointDistance(idxA: Int, idxB: Int): Float {
        val dx = contours[idxA * 3] - contours[idxB * 3]
        val dy = contours[idxA * 3 + 1] - contours[idxB * 3 + 1]
        return sqrt(dx * dx + dy * dy)
    }

    companion object {
        private const val MODEL_ASSET = "models/iris_landmark.tflite"
        private const val INPUT_SIZE = 64
        private const val CROP_IOD_SCALE = 0.85f
        private const val MIN_IOD_PX = 4f
        private const val MIN_CROP_SIDE_PX = 16
        private const val EYE_CONTOUR_POINTS = 71
        private const val IRIS_POINTS = 5

        private const val EYE_OUTER_CORNER = 0
        private const val LOWER_EYELID_OUTER = 3
        private const val LOWER_EYELID_CENTER = 4
        private const val LOWER_EYELID_INNER = 5
        private const val EYE_INNER_CORNER = 8
        private const val UPPER_EYELID_OUTER = 10
        private const val UPPER_EYELID_CENTER_OUTER = 11
        private const val UPPER_EYELID_CENTER_INNER = 12
        private const val UPPER_EYELID_INNER = 13
    }
}
