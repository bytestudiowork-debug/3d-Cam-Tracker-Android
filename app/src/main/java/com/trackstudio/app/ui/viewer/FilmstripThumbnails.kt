package com.trackstudio.app.ui.viewer

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.media.MediaMetadataRetriever
import android.net.Uri
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlin.math.abs

/**
 * Bounded, lazily filled thumbnail cache behind the editor filmstrip.
 *
 * The timeline shows the real footage, but this has to stay usable on a 2 GB
 * device: thumbnails are decoded off the main thread, one at a time, at roughly
 * 64x40 px, only for the frames currently on screen, and the cache is capped so
 * the whole strip costs well under a megabyte of heap.
 *
 * Video frames use keyframe-only retrieval (OPTION_CLOSEST_SYNC), which is the
 * cheap path on low-end hardware. Image sequences decode with a computed
 * inSampleSize so a 12 MP still never lands in memory at full size.
 */
class FilmstripThumbnails(
    private val context: Context,
    private val videoUri: Uri?,
    private val frameUris: List<Uri>,
    private val frameCount: Int,
    private val fps: Double
) {
    private val lock = Mutex()
    private val images = mutableStateMapOf<Int, ImageBitmap>()
    private var retriever: MediaMetadataRetriever? = null
    private var sequenceSampleSize = 0
    private var released = false

    /** Read from draw code; Compose tracks the read so a decoded frame repaints. */
    fun imageAt(frame: Int): ImageBitmap? = images[frame]

    /** Decode any missing thumbnails between [firstFrame] and [lastFrame]. */
    suspend fun ensureWindow(firstFrame: Int, lastFrame: Int) {
        if (frameCount <= 0) return
        val first = firstFrame.coerceIn(0, frameCount - 1)
        val last = lastFrame.coerceIn(first, frameCount - 1)
        withContext(Dispatchers.IO) {
            lock.withLock {
                if (released) return@withLock
                prune(first, last)
                for (frame in first..last) {
                    if (released) return@withLock
                    if (images.containsKey(frame)) continue
                    val bitmap = decode(frame) ?: continue
                    images[frame] = bitmap.asImageBitmap()
                }
            }
        }
    }

    fun release() {
        released = true
        images.clear()
        retriever?.let { reader -> runCatching { reader.release() } }
        retriever = null
    }

    private fun prune(first: Int, last: Int) {
        if (images.size <= MAX_THUMBNAILS) return
        val centre = (first + last) / 2
        val stale = images.keys
            .filter { it < first - PRUNE_MARGIN || it > last + PRUNE_MARGIN }
            .sortedByDescending { abs(it - centre) }
        for (key in stale) {
            if (images.size <= MAX_THUMBNAILS) break
            images.remove(key)
        }
    }

    private fun decode(frame: Int): Bitmap? {
        val raw = runCatching {
            if (videoUri != null) {
                val reader = retriever ?: MediaMetadataRetriever().also { created ->
                    created.setDataSource(context, videoUri)
                    retriever = created
                }
                reader.getFrameAtTime(frameTimeUs(frame), MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
            } else {
                val uri = frameUris.getOrNull(frame) ?: return null
                val options = BitmapFactory.Options().apply {
                    inSampleSize = sampleSize()
                    inPreferredConfig = Bitmap.Config.RGB_565
                }
                context.contentResolver.openInputStream(uri)?.use { stream ->
                    BitmapFactory.decodeStream(stream, null, options)
                }
            }
        }.getOrNull() ?: return null
        return scaleDown(raw)
    }

    private fun frameTimeUs(frame: Int): Long =
        ((frame.toDouble() / fps.coerceAtLeast(1.0)) * 1_000_000.0).toLong()

    private fun scaleDown(source: Bitmap): Bitmap {
        val width = source.width
        val height = source.height
        if (width <= 0 || height <= 0) return source
        val scale = minOf(MAX_THUMB_WIDTH.toFloat() / width, MAX_THUMB_HEIGHT.toFloat() / height)
        if (scale >= 1f) return source
        val targetWidth = (width * scale).toInt().coerceAtLeast(2)
        val targetHeight = (height * scale).toInt().coerceAtLeast(2)
        val scaled = runCatching {
            Bitmap.createScaledBitmap(source, targetWidth, targetHeight, true)
        }.getOrNull()
        if (scaled == null || scaled === source) return source
        runCatching { source.recycle() }
        return scaled
    }

    /** One sample-size probe for the whole sequence; every frame has the same size. */
    private fun sampleSize(): Int {
        if (sequenceSampleSize > 0) return sequenceSampleSize
        sequenceSampleSize = 8
        val probe = frameUris.firstOrNull() ?: return sequenceSampleSize
        runCatching {
            context.contentResolver.openInputStream(probe)?.use { stream ->
                val options = BitmapFactory.Options().apply { inJustDecodeBounds = true }
                BitmapFactory.decodeStream(stream, null, options)
                if (options.outWidth > 0) {
                    var sample = 1
                    while (options.outWidth / (sample * 2) >= MAX_THUMB_WIDTH * 2) sample *= 2
                    sequenceSampleSize = sample
                }
            }
        }
        return sequenceSampleSize
    }

    private companion object {
        const val MAX_THUMB_WIDTH = 72
        const val MAX_THUMB_HEIGHT = 44
        const val MAX_THUMBNAILS = 120
        const val PRUNE_MARGIN = 40
    }
}
