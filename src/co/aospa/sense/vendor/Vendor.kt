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

package co.aospa.sense.vendor

abstract class Vendor {
    abstract fun init()
    abstract fun release()
    abstract fun setDetectArea(left: Int, top: Int, right: Int, bottom: Int)
    abstract fun saveFeatureStart()
    abstract fun saveFeature(
        data: ByteArray?,
        width: Int,
        height: Int,
        angle: Int,
        isLive: Boolean,
        savedFeature: ByteArray?,
        image: ByteArray?,
        faceIdOut: IntArray?
    ): Int
    abstract fun saveFeatureStop()
    abstract fun compareStart()
    abstract fun compare(
        data: ByteArray?,
        width: Int,
        height: Int,
        angle: Int,
        isLive: Boolean,
        flag: Boolean,
        imageDataOut: IntArray?
    ): Int
    abstract fun compareStop()
    abstract fun deleteFeature(faceId: Int)
    abstract fun getFeatureCount(): Int
    open fun setRequireEyes(enable: Boolean) {}
}
