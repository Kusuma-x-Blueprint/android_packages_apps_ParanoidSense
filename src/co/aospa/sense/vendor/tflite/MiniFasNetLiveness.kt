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
import kotlin.math.min

/**
 * Minivision MiniFASNetV2 (Apache-2.0) passive 2D face anti-spoofing classifier
 * running on 2.7x 80x80 raw BGR NCHW crops via TensorFlow Lite.
 */
internal class MiniFasNetLiveness(
    assets: AssetManager,
    numThreads: Int
) : TfliteModel(assets, MODEL_ASSET, numThreads) {

    private val inputBuf: ByteBuffer = allocateDirectFloats(3 * INPUT_SIZE * INPUT_SIZE)
    private val outputBuf: ByteBuffer = allocateDirectFloats(3)

    fun livenessScore(frame: RgbFrame, box: FaceBox): Float {
        val boxW = max(1f, box.width)
        val boxH = max(1f, box.height)
        val scale = min(
            CROP_SCALE,
            min((frame.width - 1f) / boxW, (frame.height - 1f) / boxH)
        )
        val newW = boxW * scale
        val newH = boxH * scale

        var x1 = (box.centerX - 0.5f * newW).toInt()
        var y1 = (box.centerY - 0.5f * newH).toInt()
        var x2 = (box.centerX + 0.5f * newW).toInt()
        var y2 = (box.centerY + 0.5f * newH).toInt()
        if (x1 < 0) { x2 -= x1; x1 = 0 }
        if (y1 < 0) { y2 -= y1; y1 = 0 }
        if (x2 > frame.width) { x1 -= (x2 - frame.width); x2 = frame.width }
        if (y2 > frame.height) { y1 -= (y2 - frame.height); y2 = frame.height }

        x1 = x1.coerceIn(0, frame.width - 1)
        y1 = y1.coerceIn(0, frame.height - 1)
        val roiW = (x2 - x1).coerceIn(1, frame.width - x1)
        val roiH = (y2 - y1).coerceIn(1, frame.height - y1)

        inputBuf.clear()
        ImagePreprocessor.resizeRoiToFloatNchw(
            frame = frame,
            x1 = x1,
            y1 = y1,
            roiW = roiW,
            roiH = roiH,
            dstSize = INPUT_SIZE,
            swapRb = true,
            outBuf = inputBuf
        )
        inputBuf.rewind()
        outputBuf.clear()

        interpreter.run(inputBuf, outputBuf)
        outputBuf.rewind()
        // Class index 1 is real face probability after softmax.
        return outputBuf.getFloat(Float.SIZE_BYTES).coerceIn(0f, 1f)
    }

    companion object {
        private const val MODEL_ASSET = "models/minifasnet_v2.tflite"
        private const val INPUT_SIZE = 80
        private const val CROP_SCALE = 2.7f
    }
}
