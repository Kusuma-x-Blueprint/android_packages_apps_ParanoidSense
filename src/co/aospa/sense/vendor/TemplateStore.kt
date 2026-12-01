/*
 * Copyright (C) 2026 Paranoid Android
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

import android.content.Context
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.Log
import co.aospa.sense.util.Util
import java.io.File
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.KeyStore
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec
import kotlin.math.sqrt

/**
 * Encrypted local storage for enrolled face embeddings using AndroidKeyStore AES-256-GCM.
 */
class TemplateStore(context: Context) {

    private val storageDir: File = context.applicationContext.getDir(DATA_DIR, Context.MODE_PRIVATE)
    private val lock = Any()

    init {
        if (!storageDir.exists()) {
            storageDir.mkdirs()
        }
        ensureKey()
    }

    fun saveEmbeddings(faceId: Int, embeddings: List<FloatArray>): Boolean = synchronized(lock) {
        if (embeddings.isEmpty()) {
            Log.e(TAG, "Refusing to save empty embedding list for faceId=$faceId")
            return false
        }
        val dim = embeddings[0].size
        if (dim <= 0 || embeddings.any { it.size != dim }) {
            Log.e(TAG, "Invalid or inconsistent embedding dimensions for faceId=$faceId")
            return false
        }

        val plaintext = serializeEmbeddings(embeddings, dim)
        val encrypted = encrypt(plaintext) ?: return false

        val targetFile = templateFile(faceId)
        val tmpFile = File(storageDir, "${targetFile.name}.tmp")
        return try {
            tmpFile.writeBytes(encrypted)
            if (targetFile.exists() && !targetFile.delete()) {
                Log.w(TAG, "Failed to remove previous template file: ${targetFile.name}")
            }
            if (!tmpFile.renameTo(targetFile)) {
                tmpFile.delete()
                Log.e(TAG, "Failed to atomically rename template file for faceId=$faceId")
                false
            } else {
                if (Util.IS_DEBUG_LOGGING) {
                    Log.i(TAG, "Saved ${embeddings.size} embeddings (dim=$dim) for faceId=$faceId")
                }
                true
            }
        } catch (e: IOException) {
            tmpFile.delete()
            Log.e(TAG, "Failed to write template for faceId=$faceId", e)
            false
        }
    }

    fun loadEmbeddings(faceId: Int): List<FloatArray>? = synchronized(lock) {
        val file = templateFile(faceId)
        if (!file.exists()) {
            return null
        }
        return try {
            val encrypted = file.readBytes()
            val plaintext = decrypt(encrypted) ?: return null
            deserializeEmbeddings(plaintext)
        } catch (e: IOException) {
            Log.e(TAG, "Failed to read template for faceId=$faceId", e)
            null
        }
    }

    fun loadAllEmbeddings(): Map<Int, List<FloatArray>> = synchronized(lock) {
        val result = LinkedHashMap<Int, List<FloatArray>>()
        val files = storageDir.listFiles { _, name ->
            name.startsWith(FILE_PREFIX) && name.endsWith(FILE_SUFFIX)
        } ?: return result

        for (file in files) {
            val idStr = file.name.removePrefix(FILE_PREFIX).removeSuffix(FILE_SUFFIX)
            val faceId = idStr.toIntOrNull() ?: continue
            val embeddings = loadEmbeddings(faceId)
            if (!embeddings.isNullOrEmpty()) {
                result[faceId] = embeddings
            }
        }
        result
    }

    fun deleteTemplate(faceId: Int): Boolean = synchronized(lock) {
        val file = templateFile(faceId)
        if (!file.exists()) {
            return false
        }
        val deleted = file.delete()
        if (Util.IS_DEBUG_LOGGING) {
            Log.i(TAG, "Deleted template faceId=$faceId: $deleted")
        }
        deleted
    }

    fun deleteAllTemplates() = synchronized(lock) {
        storageDir.listFiles { _, name ->
            name.startsWith(FILE_PREFIX) && name.endsWith(FILE_SUFFIX)
        }?.forEach { it.delete() }
    }

    fun getTemplateCount(): Int = synchronized(lock) {
        storageDir.listFiles { _, name ->
            name.startsWith(FILE_PREFIX) && name.endsWith(FILE_SUFFIX)
        }?.size ?: 0
    }

    fun hasTemplate(faceId: Int): Boolean = synchronized(lock) {
        templateFile(faceId).exists()
    }

    private fun templateFile(faceId: Int): File {
        return File(storageDir, "$FILE_PREFIX$faceId$FILE_SUFFIX")
    }

    private fun ensureKey(): SecretKey? {
        return try {
            val keyStore = KeyStore.getInstance(ANDROID_KEYSTORE).apply { load(null) }
            if (keyStore.containsAlias(KEY_ALIAS)) {
                return keyStore.getKey(KEY_ALIAS, null) as? SecretKey
            }
            val keyGenerator = KeyGenerator.getInstance(
                KeyProperties.KEY_ALGORITHM_AES,
                ANDROID_KEYSTORE
            )
            val spec = KeyGenParameterSpec.Builder(
                KEY_ALIAS,
                KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT
            )
                .setKeySize(KEY_SIZE_BITS)
                .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
                .setUserAuthenticationRequired(false)
                .build()
            keyGenerator.init(spec)
            keyGenerator.generateKey()
        } catch (e: Exception) {
            Log.e(TAG, "Failed to initialize AndroidKeyStore key", e)
            null
        }
    }

    private fun encrypt(plaintext: ByteArray): ByteArray? {
        val key = ensureKey() ?: return null
        return try {
            val cipher = Cipher.getInstance(TRANSFORMATION)
            cipher.init(Cipher.ENCRYPT_MODE, key)
            val iv = cipher.iv
            if (iv.size != GCM_IV_LENGTH) {
                Log.e(TAG, "Unexpected GCM IV length: ${iv.size}")
                return null
            }
            val ciphertext = cipher.doFinal(plaintext)
            ByteArray(GCM_IV_LENGTH + ciphertext.size).apply {
                System.arraycopy(iv, 0, this, 0, GCM_IV_LENGTH)
                System.arraycopy(ciphertext, 0, this, GCM_IV_LENGTH, ciphertext.size)
            }
        } catch (e: Exception) {
            Log.e(TAG, "Failed to encrypt template", e)
            null
        }
    }

    private fun decrypt(data: ByteArray): ByteArray? {
        if (data.size <= GCM_IV_LENGTH) {
            Log.e(TAG, "Encrypted template data too short: ${data.size}")
            return null
        }
        val key = ensureKey() ?: return null
        return try {
            val iv = data.copyOfRange(0, GCM_IV_LENGTH)
            val ciphertext = data.copyOfRange(GCM_IV_LENGTH, data.size)
            val cipher = Cipher.getInstance(TRANSFORMATION)
            cipher.init(Cipher.DECRYPT_MODE, key, GCMParameterSpec(GCM_TAG_LENGTH_BITS, iv))
            cipher.doFinal(ciphertext)
        } catch (e: Exception) {
            Log.e(TAG, "Failed to decrypt template", e)
            null
        }
    }

    private fun serializeEmbeddings(embeddings: List<FloatArray>, dim: Int): ByteArray {
        val totalBytes = HEADER_SIZE_BYTES + embeddings.size * dim * Float.SIZE_BYTES
        val buffer = ByteBuffer.allocate(totalBytes).order(ByteOrder.BIG_ENDIAN)
        buffer.put(MAGIC)
        buffer.putInt(FORMAT_VERSION)
        buffer.putInt(embeddings.size)
        buffer.putInt(dim)
        for (vec in embeddings) {
            val normalized = l2Normalize(vec)
            for (v in normalized) {
                buffer.putFloat(v)
            }
        }
        return buffer.array()
    }

    private fun deserializeEmbeddings(bytes: ByteArray): List<FloatArray>? {
        if (bytes.size < HEADER_SIZE_BYTES) {
            Log.e(TAG, "Template payload truncated: ${bytes.size}")
            return null
        }
        val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.BIG_ENDIAN)
        val magic = ByteArray(MAGIC.size)
        buffer.get(magic)
        if (!magic.contentEquals(MAGIC)) {
            Log.e(TAG, "Invalid template magic")
            return null
        }
        val version = buffer.int
        if (version != FORMAT_VERSION) {
            Log.e(TAG, "Unsupported template version: $version")
            return null
        }
        val count = buffer.int
        val dim = buffer.int
        if (count <= 0 || dim <= 0) {
            Log.e(TAG, "Invalid template dimensions: count=$count, dim=$dim")
            return null
        }
        val expectedBytes = HEADER_SIZE_BYTES + count.toLong() * dim.toLong() * Float.SIZE_BYTES
        if (bytes.size.toLong() != expectedBytes) {
            Log.e(TAG, "Template size mismatch: actual=${bytes.size}, expected=$expectedBytes")
            return null
        }
        val list = ArrayList<FloatArray>(count)
        for (i in 0 until count) {
            val vec = FloatArray(dim)
            for (j in 0 until dim) {
                vec[j] = buffer.float
            }
            list.add(vec)
        }
        return list
    }

    companion object {
        private const val TAG = "TemplateStore"
        private const val DATA_DIR = "faceunlock_data"
        private const val FILE_PREFIX = "template_"
        private const val FILE_SUFFIX = ".bin"

        private const val ANDROID_KEYSTORE = "AndroidKeyStore"
        private const val KEY_ALIAS = "paranoid_sense_template_key"
        private const val KEY_SIZE_BITS = 256
        private const val TRANSFORMATION = "AES/GCM/NoPadding"
        private const val GCM_IV_LENGTH = 12
        private const val GCM_TAG_LENGTH_BITS = 128

        private val MAGIC = byteArrayOf(0x50, 0x53, 0x46, 0x54) // "PSFT"
        private const val FORMAT_VERSION = 1
        private const val HEADER_SIZE_BYTES = 16 // magic(4) + version(4) + count(4) + dim(4)

        fun l2Normalize(vec: FloatArray): FloatArray {
            var sumSq = 0.0
            for (v in vec) {
                sumSq += v * v
            }
            val norm = sqrt(sumSq).toFloat()
            if (norm <= 1e-12f) {
                return vec.copyOf()
            }
            return FloatArray(vec.size) { i -> vec[i] / norm }
        }

        fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
            if (a.size != b.size || a.isEmpty()) return -1.0f
            var dot = 0.0
            var normA = 0.0
            var normB = 0.0
            for (i in a.indices) {
                dot += a[i] * b[i]
                normA += a[i] * a[i]
                normB += b[i] * b[i]
            }
            val denom = sqrt(normA) * sqrt(normB)
            return if (denom <= 1e-12) -1.0f else (dot / denom).toFloat()
        }
    }
}
