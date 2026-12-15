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
import co.aospa.sense.vendor.TemplateStore

internal class SFaceRecognizer(
    assets: AssetManager,
    private val embeddingDim: Int,
    numThreads: Int
) : TfliteModel(assets, MODEL_ASSET, numThreads) {

    private val inputArray = FloatArray(INPUT_SIZE * INPUT_SIZE * 3)
    private val inputBuf = DirectFloatBuffer(INPUT_SIZE * INPUT_SIZE * 3)
    private val outputBuf = DirectFloatBuffer(embeddingDim)

    fun extractEmbedding(aligned112: RgbFrame): FloatArray {
        writeRawBgrPixels(aligned112)
        outputBuf.clearForOutput()

        interpreter.run(inputBuf.byteBuffer, outputBuf.byteBuffer)

        val raw = FloatArray(embeddingDim)
        outputBuf.readAll(raw)
        return TemplateStore.l2Normalize(raw)
    }

    private fun writeRawBgrPixels(frame: RgbFrame) {
        val pixels = frame.pixels
        val pixelCount = INPUT_SIZE * INPUT_SIZE
        for (i in 0 until pixelCount) {
            val base = i * 3
            inputArray[base] = (pixels[base + 2].toInt() and 0xFF).toFloat()
            inputArray[base + 1] = (pixels[base + 1].toInt() and 0xFF).toFloat()
            inputArray[base + 2] = (pixels[base].toInt() and 0xFF).toFloat()
        }
        inputBuf.writeAll(inputArray)
    }

    companion object {
        private const val MODEL_ASSET = "models/sface.tflite"
        private const val INPUT_SIZE = ImagePreprocessor.ALIGNED_SIZE
    }
}
