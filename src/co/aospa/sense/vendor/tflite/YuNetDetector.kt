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
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * OpenCV Zoo YuNet 2023mar (MIT) face detector and 5-point landmark locator
 * running at 320x320 BGR via TensorFlow Lite.
 */
internal class YuNetDetector(
    assets: AssetManager,
    numThreads: Int
) : TfliteModel(assets, MODEL_ASSET, numThreads) {

    private class StrideBuffers(val stride: Int, cells: Int) {
        val clsBuf: ByteBuffer = allocateDirectFloats(cells)
        val objBuf: ByteBuffer = allocateDirectFloats(cells)
        val bboxBuf: ByteBuffer = allocateDirectFloats(cells * 4)
        val kpsBuf: ByteBuffer = allocateDirectFloats(cells * 10)

        val cls = FloatArray(cells)
        val obj = FloatArray(cells)
        val bbox = FloatArray(cells * 4)
        val kps = FloatArray(cells * 10)
    }

    private val inputBuf: ByteBuffer = allocateDirectFloats(INPUT_SIZE * INPUT_SIZE * 3)
    private val strides = listOf(
        StrideBuffers(8, 1600),
        StrideBuffers(16, 400),
        StrideBuffers(32, 100)
    )
    private val outputMap: Map<Int, Any> = buildMap(12) {
        for (sb in strides) {
            put(interpreter.getOutputIndex("cls_${sb.stride}"), sb.clsBuf)
            put(interpreter.getOutputIndex("obj_${sb.stride}"), sb.objBuf)
            put(interpreter.getOutputIndex("bbox_${sb.stride}"), sb.bboxBuf)
            put(interpreter.getOutputIndex("kps_${sb.stride}"), sb.kpsBuf)
        }
    }

    fun detect(frame: RgbFrame): List<DetectedFace> {
        val scale: Float
        val newW: Int
        val newH: Int
        if (frame.width >= frame.height) {
            scale = INPUT_SIZE.toFloat() / frame.width.toFloat()
            newW = INPUT_SIZE
            newH = max(1, (frame.height * scale).roundToInt())
        } else {
            scale = INPUT_SIZE.toFloat() / frame.height.toFloat()
            newH = INPUT_SIZE
            newW = max(1, (frame.width * scale).roundToInt())
        }

        // Zero-pad letterbox canvas, then draw top-left resized BGR ROI.
        inputBuf.clear()
        val totalFloats = INPUT_SIZE * INPUT_SIZE * 3
        for (i in 0 until totalFloats) {
            inputBuf.putFloat(i * Float.SIZE_BYTES, 0f)
        }
        ImagePreprocessor.resizeRoiToFloatNhwc(
            frame = frame,
            x1 = 0,
            y1 = 0,
            roiW = frame.width,
            roiH = frame.height,
            dstW = newW,
            dstH = newH,
            dstStrideW = INPUT_SIZE,
            swapRb = true,
            flipH = false,
            scale = 1f,
            outBuf = inputBuf
        )
        inputBuf.rewind()
        for (sb in strides) {
            sb.clsBuf.clear()
            sb.objBuf.clear()
            sb.bboxBuf.clear()
            sb.kpsBuf.clear()
        }

        interpreter.runForMultipleInputsOutputs(arrayOf(inputBuf), outputMap)

        val proposals = ArrayList<DetectedFace>(16)
        for (sb in strides) {
            readFloats(sb.clsBuf, sb.cls)
            readFloats(sb.objBuf, sb.obj)
            readFloats(sb.bboxBuf, sb.bbox)
            readFloats(sb.kpsBuf, sb.kps)
            decodeStride(sb, proposals)
        }

        val kept = applyNms(proposals, NMS_THRESHOLD)
        val invScale = 1f / scale
        return kept.mapNotNull { face ->
            val scaledBox = face.box.scaled(invScale)
            if (scaledBox.width > 0f && scaledBox.height > 0f) {
                DetectedFace(scaledBox, face.landmarks.scaled(invScale))
            } else {
                null
            }
        }
    }

    private fun decodeStride(sb: StrideBuffers, out: MutableList<DetectedFace>) {
        val featW = INPUT_SIZE / sb.stride
        val featH = INPUT_SIZE / sb.stride
        val strideF = sb.stride.toFloat()

        for (y in 0 until featH) {
            for (x in 0 until featW) {
                val idx = y * featW + x
                val score = sqrt(sb.cls[idx].coerceIn(0f, 1f) * sb.obj[idx].coerceIn(0f, 1f))
                if (score < PROB_THRESHOLD) continue

                val bIdx = idx * 4
                val cx = (x + sb.bbox[bIdx]) * strideF
                val cy = (y + sb.bbox[bIdx + 1]) * strideF
                val bw = exp(sb.bbox[bIdx + 2]) * strideF
                val bh = exp(sb.bbox[bIdx + 3]) * strideF

                val kIdx = idx * 10
                val landmarks = FaceLandmarks(
                    leftEye = Point2f((x + sb.kps[kIdx]) * strideF, (y + sb.kps[kIdx + 1]) * strideF),
                    rightEye = Point2f((x + sb.kps[kIdx + 2]) * strideF, (y + sb.kps[kIdx + 3]) * strideF),
                    nose = Point2f((x + sb.kps[kIdx + 4]) * strideF, (y + sb.kps[kIdx + 5]) * strideF),
                    leftMouth = Point2f((x + sb.kps[kIdx + 6]) * strideF, (y + sb.kps[kIdx + 7]) * strideF),
                    rightMouth = Point2f((x + sb.kps[kIdx + 8]) * strideF, (y + sb.kps[kIdx + 9]) * strideF)
                )
                out.add(
                    DetectedFace(
                        box = FaceBox(
                            left = cx - 0.5f * bw,
                            top = cy - 0.5f * bh,
                            right = cx + 0.5f * bw,
                            bottom = cy + 0.5f * bh,
                            score = score
                        ),
                        landmarks = landmarks
                    )
                )
            }
        }
    }

    private fun applyNms(proposals: MutableList<DetectedFace>, threshold: Float): List<DetectedFace> {
        proposals.sortByDescending { it.box.score }
        val kept = ArrayList<DetectedFace>(proposals.size)
        val suppressed = BooleanArray(proposals.size)
        for (i in proposals.indices) {
            if (suppressed[i]) continue
            kept.add(proposals[i])
            for (j in i + 1 until proposals.size) {
                if (!suppressed[j] && proposals[i].box.iou(proposals[j].box) > threshold) {
                    suppressed[j] = true
                }
            }
        }
        return kept
    }

    companion object {
        private const val MODEL_ASSET = "models/yunet.tflite"
        private const val INPUT_SIZE = 320
        private const val PROB_THRESHOLD = 0.60f
        private const val NMS_THRESHOLD = 0.35f
    }
}
