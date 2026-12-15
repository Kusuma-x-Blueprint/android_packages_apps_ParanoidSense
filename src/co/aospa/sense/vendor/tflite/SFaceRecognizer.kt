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
import java.nio.ByteBuffer

/**
 * OpenCV Zoo SFace 2021dec (Apache-2.0) 128-D face recognizer running on
 * 112x112 raw BGR NHWC crops via TensorFlow Lite.
 */
internal class SFaceRecognizer(
    assets: AssetManager,
    private val embeddingDim: Int,
    numThreads: Int
) : TfliteModel(assets, MODEL_ASSET, numThreads) {

    private val inputBuf: ByteBuffer = allocateDirectFloats(INPUT_SIZE * INPUT_SIZE * 3)
    private val outputBuf: ByteBuffer = allocateDirectFloats(embeddingDim)

    fun extractEmbedding(aligned112: RgbFrame): FloatArray {
        val pixels = aligned112.pixels
        val pixelCount = INPUT_SIZE * INPUT_SIZE
        inputBuf.clear()
        // SFace expects raw [0..255] BGR NHWC; (x - 127.5) / 128 normalization is baked in.
        for (i in 0 until pixelCount) {
            val base = i * 3
            inputBuf.putFloat((pixels[base + 2].toInt() and 0xFF).toFloat())
            inputBuf.putFloat((pixels[base + 1].toInt() and 0xFF).toFloat())
            inputBuf.putFloat((pixels[base].toInt() and 0xFF).toFloat())
        }
        inputBuf.rewind()
        outputBuf.clear()

        interpreter.run(inputBuf, outputBuf)

        val raw = FloatArray(embeddingDim)
        readFloats(outputBuf, raw)
        return TemplateStore.l2Normalize(raw)
    }

    companion object {
        private const val MODEL_ASSET = "models/sface.tflite"
        private const val INPUT_SIZE = ImagePreprocessor.ALIGNED_SIZE
    }
}
