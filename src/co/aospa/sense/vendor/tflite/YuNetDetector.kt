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
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sqrt

internal class YuNetDetector(
    assets: AssetManager,
    numThreads: Int
) : TfliteModel(assets, MODEL_ASSET, numThreads) {

    private class StrideBuffers(val stride: Int, cells: Int) {
        val clsBuf = DirectFloatBuffer(cells)
        val objBuf = DirectFloatBuffer(cells)
        val bboxBuf = DirectFloatBuffer(cells * 4)
        val kpsBuf = DirectFloatBuffer(cells * 10)

        val cls = FloatArray(cells)
        val obj = FloatArray(cells)
        val bbox = FloatArray(cells * 4)
        val kps = FloatArray(cells * 10)
    }

    private val inputArray = FloatArray(INPUT_SIZE * INPUT_SIZE * 3)
    private val inputBuf = DirectFloatBuffer(INPUT_SIZE * INPUT_SIZE * 3)
    private var lastResizedW = -1
    private var lastResizedH = -1

    private val strides = listOf(
        StrideBuffers(8, 1600),
        StrideBuffers(16, 400),
        StrideBuffers(32, 100)
    )
    private val outputMap: Map<Int, Any> = buildMap(12) {
        for (sb in strides) {
            put(interpreter.getOutputIndex("cls_${sb.stride}"), sb.clsBuf.byteBuffer)
            put(interpreter.getOutputIndex("obj_${sb.stride}"), sb.objBuf.byteBuffer)
            put(interpreter.getOutputIndex("bbox_${sb.stride}"), sb.bboxBuf.byteBuffer)
            put(interpreter.getOutputIndex("kps_${sb.stride}"), sb.kpsBuf.byteBuffer)
        }
    }

    fun detect(frame: RgbFrame): List<DetectedFace> {
        val scale = prepareLetterboxedBgrInput(frame)
        for (sb in strides) {
            sb.clsBuf.clearForOutput()
            sb.objBuf.clearForOutput()
            sb.bboxBuf.clearForOutput()
            sb.kpsBuf.clearForOutput()
        }

        interpreter.runForMultipleInputsOutputs(arrayOf(inputBuf.byteBuffer), outputMap)

        val proposals = ArrayList<DetectedFace>(16)
        for (sb in strides) {
            sb.clsBuf.readAll(sb.cls)
            sb.objBuf.readAll(sb.obj)
            sb.bboxBuf.readAll(sb.bbox)
            sb.kpsBuf.readAll(sb.kps)
            decodeStride(sb, proposals)
        }

        val invScale = 1f / scale
        return applyNms(proposals, NMS_THRESHOLD).mapNotNull { face ->
            val scaledBox = face.box.scaled(invScale)
            if (scaledBox.width > 0f && scaledBox.height > 0f) {
                DetectedFace(scaledBox, face.landmarks.scaled(invScale))
            } else {
                null
            }
        }
    }

    private fun prepareLetterboxedBgrInput(frame: RgbFrame): Float {
        val scale: Float
        val resizedW: Int
        val resizedH: Int
        if (frame.width >= frame.height) {
            scale = INPUT_SIZE.toFloat() / frame.width.toFloat()
            resizedW = INPUT_SIZE
            resizedH = max(1, (frame.height * scale).roundToInt())
        } else {
            scale = INPUT_SIZE.toFloat() / frame.height.toFloat()
            resizedH = INPUT_SIZE
            resizedW = max(1, (frame.width * scale).roundToInt())
        }

        if (resizedW != lastResizedW || resizedH != lastResizedH) {
            inputArray.fill(0f)
            lastResizedW = resizedW
            lastResizedH = resizedH
        }
        ImagePreprocessor.resizeRoiToFloatNhwc(
            frame = frame,
            roi = CropRect(0, 0, frame.width, frame.height),
            dstW = resizedW,
            dstH = resizedH,
            dstStrideW = INPUT_SIZE,
            channelOrder = ChannelOrder.BGR,
            flipHorizontal = false,
            scale = 1f,
            outArray = inputArray
        )
        inputBuf.writeAll(inputArray)
        return scale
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
