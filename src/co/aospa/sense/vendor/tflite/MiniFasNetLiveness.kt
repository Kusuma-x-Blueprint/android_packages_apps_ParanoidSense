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

internal class MiniFasNetLiveness(
    assets: AssetManager,
    numThreads: Int
) : TfliteModel(assets, MODEL_ASSET, numThreads) {

    private val inputBuf: ByteBuffer = allocateDirectFloats(3 * INPUT_SIZE * INPUT_SIZE)
    private val outputBuf: ByteBuffer = allocateDirectFloats(CLASS_COUNT)

    fun livenessScore(frame: RgbFrame, box: FaceBox): Float {
        val boxW = max(1f, box.width)
        val boxH = max(1f, box.height)
        val scale = min(
            CROP_SCALE,
            min((frame.width - 1f) / boxW, (frame.height - 1f) / boxH)
        )
        val roi = CropRect.clampedCentered(
            centerX = box.centerX,
            centerY = box.centerY,
            cropWidth = boxW * scale,
            cropHeight = boxH * scale,
            frameWidth = frame.width,
            frameHeight = frame.height
        )

        inputBuf.clear()
        ImagePreprocessor.resizeRoiToFloatNchw(
            frame = frame,
            roi = roi,
            dstSize = INPUT_SIZE,
            channelOrder = ChannelOrder.BGR,
            outBuf = inputBuf
        )
        inputBuf.rewind()
        outputBuf.clear()

        interpreter.run(inputBuf, outputBuf)
        outputBuf.rewind()
        return outputBuf.getFloat(REAL_FACE_CLASS_INDEX * Float.SIZE_BYTES).coerceIn(0f, 1f)
    }

    companion object {
        private const val MODEL_ASSET = "models/minifasnet_v2.tflite"
        private const val INPUT_SIZE = 80
        private const val CROP_SCALE = 2.7f
        private const val CLASS_COUNT = 3
        private const val REAL_FACE_CLASS_INDEX = 1
    }
}
