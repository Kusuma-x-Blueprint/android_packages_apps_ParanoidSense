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
import java.nio.ByteBuffer
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Google MediaPipe iris_landmark (Apache-2.0) per-eye Eye Aspect Ratio (EAR)
 * evaluator on 64x64 [0..1] RGB crops via TensorFlow Lite.
 */
internal class IrisEyeDetector(
    assets: AssetManager,
    numThreads: Int
) : TfliteModel(assets, MODEL_ASSET, numThreads) {

    private val inputBuf: ByteBuffer = allocateDirectFloats(INPUT_SIZE * INPUT_SIZE * 3)
    private val contoursBuf: ByteBuffer = allocateDirectFloats(71 * 3)
    private val irisBuf: ByteBuffer = allocateDirectFloats(5 * 3)
    private val contours = FloatArray(71 * 3)
    private val outputMap: Map<Int, Any> = buildMap(2) {
        put(0, contoursBuf)
        if (interpreter.outputTensorCount > 1) {
            put(1, irisBuf)
        }
    }

    fun eyeAspectRatio(frame: RgbFrame, landmarks: FaceLandmarks): Float {
        val iod = landmarks.interOcularDistance
        if (iod < 4f) return 1.0f

        val side = max(16, (iod * CROP_IOD_SCALE).roundToInt())
        val leftEar = singleEyeEar(frame, landmarks.leftEye, side, flipH = false)
        val rightEar = singleEyeEar(frame, landmarks.rightEye, side, flipH = true)
        if (leftEar < 0f || rightEar < 0f) return 1.0f
        return 0.5f * (leftEar + rightEar)
    }

    private fun singleEyeEar(frame: RgbFrame, center: Point2f, side: Int, flipH: Boolean): Float {
        val cx = center.x.roundToInt()
        val cy = center.y.roundToInt()
        var x1 = cx - side / 2
        var y1 = cy - side / 2
        var x2 = x1 + side
        var y2 = y1 + side
        if (x1 < 0) { x2 -= x1; x1 = 0 }
        if (y1 < 0) { y2 -= y1; y1 = 0 }
        if (x2 > frame.width) { x1 -= (x2 - frame.width); x2 = frame.width }
        if (y2 > frame.height) { y1 -= (y2 - frame.height); y2 = frame.height }

        x1 = x1.coerceIn(0, frame.width - 1)
        y1 = y1.coerceIn(0, frame.height - 1)
        val roiW = (x2 - x1).coerceIn(1, frame.width - x1)
        val roiH = (y2 - y1).coerceIn(1, frame.height - y1)

        inputBuf.clear()
        ImagePreprocessor.resizeRoiToFloatNhwc(
            frame = frame,
            x1 = x1,
            y1 = y1,
            roiW = roiW,
            roiH = roiH,
            dstW = INPUT_SIZE,
            dstH = INPUT_SIZE,
            dstStrideW = INPUT_SIZE,
            swapRb = false,
            flipH = flipH,
            scale = 1f / 255f,
            outBuf = inputBuf
        )
        inputBuf.rewind()
        contoursBuf.clear()
        irisBuf.clear()

        interpreter.runForMultipleInputsOutputs(arrayOf(inputBuf), outputMap)
        readFloats(contoursBuf, contours)

        val horiz = pointDistance(0, 8)
        if (horiz < 1e-3f) return -1f
        // Official MediaPipe iris_landmark 71-point eye contour:
        //   Lower contour (0..8): 0 (outer), 3, 4 (center), 5, 8 (inner)
        //   Upper contour (9..14): 9, 10, 11, 12, 13, 14
        return (pointDistance(10, 3) + pointDistance(11, 4) +
            pointDistance(12, 4) + pointDistance(13, 5)) / (4f * horiz)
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
    }
}
