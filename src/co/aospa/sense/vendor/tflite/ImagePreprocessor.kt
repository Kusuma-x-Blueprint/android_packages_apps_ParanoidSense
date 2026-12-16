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

import java.nio.ByteBuffer
import kotlin.math.min
import kotlin.math.roundToInt

internal class ImagePreprocessor {

    private var rgbRaw = ByteArray(0)
    private var rgbRotated = ByteArray(0)
    private val alignedRgb112 = ByteArray(ALIGNED_SIZE * ALIGNED_SIZE * 3)
    private val landmarkScratch = FloatArray(10)
    private val inverseTransform = FloatArray(6)

    fun release() {
        rgbRaw = ByteArray(0)
        rgbRotated = ByteArray(0)
    }

    fun decodeUpright(
        nv21: ByteArray,
        width: Int,
        height: Int,
        rotationDegrees: Int
    ): RgbFrame {
        val rawBytes = width * height * 3
        if (rgbRaw.size < rawBytes) {
            rgbRaw = ByteArray(rawBytes)
        }
        nv21ToRgb(nv21, width, height, rgbRaw)

        val normRot = ((rotationDegrees % 360) + 360) % 360
        if (normRot != 90 && normRot != 180 && normRot != 270) {
            return RgbFrame(rgbRaw, width, height)
        }

        if (rgbRotated.size < rawBytes) {
            rgbRotated = ByteArray(rawBytes)
        }
        rotateRgb(rgbRaw, width, height, rgbRotated, normRot)
        val uprightW = if (normRot == 90 || normRot == 270) height else width
        val uprightH = if (normRot == 90 || normRot == 270) width else height
        return RgbFrame(rgbRotated, uprightW, uprightH)
    }

    fun alignFace112(frame: RgbFrame, landmarks: FaceLandmarks): RgbFrame {
        landmarks.copyToArray(landmarkScratch)
        computeInverseSimilarityTransform(landmarkScratch, inverseTransform)

        val a = inverseTransform[0]
        val b = inverseTransform[1]
        val tx = inverseTransform[2]
        val c = inverseTransform[3]
        val d = inverseTransform[4]
        val ty = inverseTransform[5]

        var dstIdx = 0
        for (y in 0 until ALIGNED_SIZE) {
            val fy = y.toFloat()
            for (x in 0 until ALIGNED_SIZE) {
                val fx = x.toFloat()
                val sx = a * fx + b * fy + tx
                val sy = c * fx + d * fy + ty
                val px = sampleRgbBilinearPacked(frame.pixels, frame.width, frame.height, sx, sy)
                alignedRgb112[dstIdx++] = ((px ushr 16) and 0xFF).toByte()
                alignedRgb112[dstIdx++] = ((px ushr 8) and 0xFF).toByte()
                alignedRgb112[dstIdx++] = (px and 0xFF).toByte()
            }
        }
        return RgbFrame(alignedRgb112, ALIGNED_SIZE, ALIGNED_SIZE)
    }

    private fun nv21ToRgb(nv21: ByteArray, width: Int, height: Int, rgb: ByteArray) {
        val frameSize = width * height
        var dst = 0
        for (y in 0 until height) {
            val yRow = y * width
            val vuRow = frameSize + (y shr 1) * width
            for (x in 0 until width) {
                val yVal = nv21[yRow + x].toInt() and 0xFF
                val uvIdx = vuRow + (x and 1.inv())
                val v = (nv21[uvIdx].toInt() and 0xFF) - 128
                val u = (nv21[uvIdx + 1].toInt() and 0xFF) - 128

                val r = yVal + ((1436 * v) shr 10)
                val g = yVal - ((352 * u + 731 * v) shr 10)
                val b = yVal + ((1815 * u) shr 10)

                rgb[dst++] = r.coerceIn(0, 255).toByte()
                rgb[dst++] = g.coerceIn(0, 255).toByte()
                rgb[dst++] = b.coerceIn(0, 255).toByte()
            }
        }
    }

    private fun rotateRgb(src: ByteArray, srcW: Int, srcH: Int, dst: ByteArray, rotCw: Int) {
        when (rotCw) {
            90 -> {
                val dstW = srcH
                for (y in 0 until srcH) {
                    val sRow = y * srcW * 3
                    val dx = srcH - 1 - y
                    for (x in 0 until srcW) {
                        val s = sRow + x * 3
                        val d = (x * dstW + dx) * 3
                        dst[d] = src[s]
                        dst[d + 1] = src[s + 1]
                        dst[d + 2] = src[s + 2]
                    }
                }
            }
            270 -> {
                val dstW = srcH
                for (y in 0 until srcH) {
                    val sRow = y * srcW * 3
                    val dx = y
                    for (x in 0 until srcW) {
                        val s = sRow + x * 3
                        val dy = srcW - 1 - x
                        val d = (dy * dstW + dx) * 3
                        dst[d] = src[s]
                        dst[d + 1] = src[s + 1]
                        dst[d + 2] = src[s + 2]
                    }
                }
            }
            180 -> {
                val n = srcW * srcH
                for (i in 0 until n) {
                    val s = i * 3
                    val d = (n - 1 - i) * 3
                    dst[d] = src[s]
                    dst[d + 1] = src[s + 1]
                    dst[d + 2] = src[s + 2]
                }
            }
        }
    }

    private fun computeInverseSimilarityTransform(srcPts: FloatArray, out: FloatArray) {
        var dstMeanX = 0.0
        var dstMeanY = 0.0
        var srcMeanX = 0.0
        var srcMeanY = 0.0
        for (i in 0 until 5) {
            dstMeanX += ARCFACE_REF_X[i]
            dstMeanY += ARCFACE_REF_Y[i]
            srcMeanX += srcPts[2 * i]
            srcMeanY += srcPts[2 * i + 1]
        }
        dstMeanX /= 5.0
        dstMeanY /= 5.0
        srcMeanX /= 5.0
        srcMeanY /= 5.0

        var denom = 0.0
        var aNum = 0.0
        var bNum = 0.0
        for (i in 0 until 5) {
            val dx = ARCFACE_REF_X[i] - dstMeanX
            val dy = ARCFACE_REF_Y[i] - dstMeanY
            val sx = srcPts[2 * i] - srcMeanX
            val sy = srcPts[2 * i + 1] - srcMeanY
            denom += dx * dx + dy * dy
            aNum += dx * sx + dy * sy
            bNum += dx * sy - dy * sx
        }

        var a = 1.0
        var b = 0.0
        if (denom > 1e-6) {
            a = aNum / denom
            b = bNum / denom
        }
        val tx = srcMeanX - (a * dstMeanX - b * dstMeanY)
        val ty = srcMeanY - (b * dstMeanX + a * dstMeanY)

        out[0] = a.toFloat()
        out[1] = (-b).toFloat()
        out[2] = tx.toFloat()
        out[3] = b.toFloat()
        out[4] = a.toFloat()
        out[5] = ty.toFloat()
    }

    companion object {
        const val ALIGNED_SIZE = 112

        private val ARCFACE_REF_X = doubleArrayOf(38.2946, 73.5318, 56.0252, 41.5493, 70.7299)
        private val ARCFACE_REF_Y = doubleArrayOf(51.6963, 51.5014, 71.7366, 92.3655, 92.2041)

        fun sampleRgbBilinearPacked(
            rgb: ByteArray,
            width: Int,
            height: Int,
            sxIn: Float,
            syIn: Float
        ): Int {
            val sx = sxIn.coerceIn(0f, (width - 1).toFloat())
            val sy = syIn.coerceIn(0f, (height - 1).toFloat())

            val x0 = sx.toInt()
            val y0 = sy.toInt()
            val x1 = min(x0 + 1, width - 1)
            val y1 = min(y0 + 1, height - 1)

            val fx = sx - x0
            val fy = sy - y0
            val w00 = (1f - fx) * (1f - fy)
            val w10 = fx * (1f - fy)
            val w01 = (1f - fx) * fy
            val w11 = fx * fy

            val i00 = (y0 * width + x0) * 3
            val i10 = (y0 * width + x1) * 3
            val i01 = (y1 * width + x0) * 3
            val i11 = (y1 * width + x1) * 3

            val r = ((rgb[i00].toInt() and 0xFF) * w00 +
                (rgb[i10].toInt() and 0xFF) * w10 +
                (rgb[i01].toInt() and 0xFF) * w01 +
                (rgb[i11].toInt() and 0xFF) * w11).roundToInt().coerceIn(0, 255)
            val g = ((rgb[i00 + 1].toInt() and 0xFF) * w00 +
                (rgb[i10 + 1].toInt() and 0xFF) * w10 +
                (rgb[i01 + 1].toInt() and 0xFF) * w01 +
                (rgb[i11 + 1].toInt() and 0xFF) * w11).roundToInt().coerceIn(0, 255)
            val b = ((rgb[i00 + 2].toInt() and 0xFF) * w00 +
                (rgb[i10 + 2].toInt() and 0xFF) * w10 +
                (rgb[i01 + 2].toInt() and 0xFF) * w01 +
                (rgb[i11 + 2].toInt() and 0xFF) * w11).roundToInt().coerceIn(0, 255)

            return (r shl 16) or (g shl 8) or b
        }

        fun resizeRoiToFloatNhwc(
            frame: RgbFrame,
            roi: CropRect,
            dstW: Int,
            dstH: Int,
            dstStrideW: Int,
            channelOrder: ChannelOrder,
            flipHorizontal: Boolean,
            scale: Float,
            outBuf: ByteBuffer
        ) {
            val scaleX = roi.width.toFloat() / dstW.toFloat()
            val scaleY = roi.height.toFloat() / dstH.toFloat()

            for (dy in 0 until dstH) {
                val sy = roi.top + (dy + 0.5f) * scaleY - 0.5f
                val rowOffset = dy * dstStrideW * 3
                for (dx in 0 until dstW) {
                    val srcDx = if (flipHorizontal) (dstW - 1 - dx) else dx
                    val sx = roi.left + (srcDx + 0.5f) * scaleX - 0.5f
                    val px = sampleRgbBilinearPacked(frame.pixels, frame.width, frame.height, sx, sy)
                    val r = ((px ushr 16) and 0xFF) * scale
                    val g = ((px ushr 8) and 0xFF) * scale
                    val b = (px and 0xFF) * scale
                    val bytePos = (rowOffset + dx * 3) * Float.SIZE_BYTES
                    when (channelOrder) {
                        ChannelOrder.BGR -> {
                            outBuf.putFloat(bytePos, b)
                            outBuf.putFloat(bytePos + 4, g)
                            outBuf.putFloat(bytePos + 8, r)
                        }
                        ChannelOrder.RGB -> {
                            outBuf.putFloat(bytePos, r)
                            outBuf.putFloat(bytePos + 4, g)
                            outBuf.putFloat(bytePos + 8, b)
                        }
                    }
                }
            }
        }

        fun resizeRoiToFloatNchw(
            frame: RgbFrame,
            roi: CropRect,
            dstSize: Int,
            channelOrder: ChannelOrder,
            outBuf: ByteBuffer
        ) {
            val plane = dstSize * dstSize
            val scaleX = roi.width.toFloat() / dstSize.toFloat()
            val scaleY = roi.height.toFloat() / dstSize.toFloat()

            for (dy in 0 until dstSize) {
                val sy = roi.top + (dy + 0.5f) * scaleY - 0.5f
                for (dx in 0 until dstSize) {
                    val sx = roi.left + (dx + 0.5f) * scaleX - 0.5f
                    val idx = dy * dstSize + dx
                    val px = sampleRgbBilinearPacked(frame.pixels, frame.width, frame.height, sx, sy)
                    val r = ((px ushr 16) and 0xFF).toFloat()
                    val g = ((px ushr 8) and 0xFF).toFloat()
                    val b = (px and 0xFF).toFloat()
                    val c0 = if (channelOrder == ChannelOrder.BGR) b else r
                    val c2 = if (channelOrder == ChannelOrder.BGR) r else b
                    outBuf.putFloat(idx * Float.SIZE_BYTES, c0)
                    outBuf.putFloat((plane + idx) * Float.SIZE_BYTES, g)
                    outBuf.putFloat((2 * plane + idx) * Float.SIZE_BYTES, c2)
                }
            }
        }
    }
}
