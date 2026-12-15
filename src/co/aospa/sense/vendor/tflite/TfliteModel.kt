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
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

/**
 * Shared AutoCloseable helper for zero-copy TFLite Interpreter lifecycle and
 * native-order direct float ByteBuffer utilities.
 */
internal open class TfliteModel(
    assets: AssetManager,
    assetPath: String,
    numThreads: Int
) : AutoCloseable {

    protected val interpreter: Interpreter = Interpreter(
        loadMappedModel(assets, assetPath),
        Interpreter.Options()
            .setNumThreads(numThreads)
            .setUseXNNPACK(true)
    )

    override fun close() {
        interpreter.close()
    }

    companion object {
        fun loadMappedModel(assets: AssetManager, assetPath: String): MappedByteBuffer {
            assets.openFd(assetPath).use { afd ->
                FileInputStream(afd.fileDescriptor).use { fis ->
                    return fis.channel.map(
                        FileChannel.MapMode.READ_ONLY,
                        afd.startOffset,
                        afd.declaredLength
                    )
                }
            }
        }

        fun allocateDirectFloats(count: Int): ByteBuffer {
            return ByteBuffer.allocateDirect(count * Float.SIZE_BYTES)
                .order(ByteOrder.nativeOrder())
        }

        fun readFloats(buf: ByteBuffer, dst: FloatArray) {
            buf.rewind()
            buf.asFloatBuffer().get(dst)
        }
    }
}
