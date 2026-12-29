package com.trackstudio.app.data.io

import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.os.Build
import android.os.SystemClock
import android.media.Image
import android.net.Uri
import android.provider.OpenableColumns
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import java.io.Closeable
import kotlin.math.max
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock


/** Provider-safe source setup. Some document providers reject the Uri overload
 * but expose the same content through an AssetFileDescriptor. */
internal fun setExtractorDataSource(context: Context, uri: Uri, extractor: MediaExtractor) {
    try {
        extractor.setDataSource(context, uri, null)
    } catch (first: Exception) {
        val descriptor = context.contentResolver.openAssetFileDescriptor(uri, "r") ?: throw first
        descriptor.use {
            try {
                if (it.length >= 0L) extractor.setDataSource(it.fileDescriptor, it.startOffset, it.length)
                else extractor.setDataSource(it.fileDescriptor)
            } catch (fallback: Exception) {
                fallback.addSuppressed(first)
                throw fallback
            }
        }
    }
}

internal fun setRetrieverDataSource(context: Context, uri: Uri, retriever: MediaMetadataRetriever) {
    try {
        retriever.setDataSource(context, uri)
    } catch (first: Exception) {
        val descriptor = context.contentResolver.openAssetFileDescriptor(uri, "r") ?: throw first
        descriptor.use {
            if (it.length >= 0L) retriever.setDataSource(it.fileDescriptor, it.startOffset, it.length)
            else retriever.setDataSource(it.fileDescriptor)
        }
    }
}

data class VideoSourceInfo(
    val width: Int,
    val height: Int,
    val frameCount: Int,
    val frameRate: Double,
    val durationUs: Long,
    val rotationDegrees: Int,
    val sizeBytes: Long,
    val mimeType: String? = null,
    val bitrate: Int? = null,
    val colorStandard: Int? = null,
    val colorTransfer: Int? = null,
    val colorRange: Int? = null,
    val colorHdr: Boolean = false,
    val codecProfile: Int? = null,
    val hasAudio: Boolean = false,
    val audioSampleRate: Int? = null,
    val audioChannelCount: Int? = null,
    val frameIntervalUs: Long? = null,
    val frameCountEstimated: Boolean = false
)

/**
 * Two-stage, best-effort probe. Retriever supplies container display metadata;
 * extractor supplies track timing, codec and colour information. Missing
 * optional fields never make an otherwise readable video fail import.
 */
object VideoSourceProbe {
    fun probe(context: Context, uri: Uri): VideoSourceInfo {
        var rawWidth = 0
        var rawHeight = 0
        var rotation = 0
        var durationUs = 0L

        val retriever = MediaMetadataRetriever()
        try {
            // Retriever is an enrichment pass only: extractor metadata remains
            // authoritative when a document provider cannot expose retriever access.
            runCatching {
                setRetrieverDataSource(context, uri, retriever)
                rawWidth = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)
                    ?.toIntOrNull() ?: 0
                rawHeight = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)
                    ?.toIntOrNull() ?: 0
                rotation = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION)
                    ?.toIntOrNull() ?: 0
                durationUs = (retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                    ?.toLongOrNull() ?: 0L) * 1000L
            }
        } finally {
            runCatching { retriever.release() }
        }

        val extractor = MediaExtractor()
        try {
            setExtractorDataSource(context, uri, extractor)
            var selected: MediaFormat? = null
            var selectedTrack = -1
            for (i in 0 until extractor.trackCount) {
                val candidate = extractor.getTrackFormat(i)
                if (candidate.getString(MediaFormat.KEY_MIME)?.startsWith("video/") == true) {
                    selected = candidate
                    selectedTrack = i
                    break
                }
            }
            check(selectedTrack >= 0) { "The selected file does not contain a video stream." }
            val format = requireNotNull(selected)
            val mime = format.getString(MediaFormat.KEY_MIME)
            val trackWidth = runCatching { format.getInteger(MediaFormat.KEY_WIDTH) }.getOrDefault(0)
            val trackHeight = runCatching { format.getInteger(MediaFormat.KEY_HEIGHT) }.getOrDefault(0)
            if (rawWidth <= 0) rawWidth = trackWidth
            if (rawHeight <= 0) rawHeight = trackHeight
            if (durationUs <= 0L) durationUs = runCatching {
                format.getLong(MediaFormat.KEY_DURATION)
            }.getOrDefault(0L)

            val nominalFps = runCatching { format.getInteger(MediaFormat.KEY_FRAME_RATE).toDouble() }
                .getOrDefault(0.0).takeIf { it > 0.0 } ?: 24.0
            val bitrate = runCatching { format.getInteger(MediaFormat.KEY_BIT_RATE) }.getOrNull()
            val colorStandard = optionalInt(format, MediaFormat.KEY_COLOR_STANDARD)
            val colorTransfer = optionalInt(format, MediaFormat.KEY_COLOR_TRANSFER)
            val colorRange = optionalInt(format, MediaFormat.KEY_COLOR_RANGE)
            val profile = optionalInt(format, MediaFormat.KEY_PROFILE)
            val hdr = colorTransfer == MediaFormat.COLOR_TRANSFER_ST2084 ||
                colorTransfer == MediaFormat.COLOR_TRANSFER_HLG
            extractor.selectTrack(selectedTrack)
            var count = 0
            var firstPts = -1L
            var lastPts = -1L
            while (extractor.sampleTrackIndex == selectedTrack) {
                val pts = extractor.sampleTime
                if (pts >= 0L) {
                    if (firstPts < 0L) firstPts = pts
                    lastPts = pts
                    count++
                }
                if (!extractor.advance()) break
            }
            check(count >= 1) { "The video stream contains no readable samples." }
            val measuredFps = if (count > 1 && lastPts > firstPts) {
                (count - 1) * 1_000_000.0 / (lastPts - firstPts)
            } else nominalFps
            val size = runCatching {
                context.contentResolver.query(uri, arrayOf(OpenableColumns.SIZE), null, null, null)
                    ?.use { cursor -> if (cursor.moveToFirst() && !cursor.isNull(0)) cursor.getLong(0) else 0L }
                    ?: 0L
            }.getOrDefault(0L)
            val rotated = ((rotation % 360) + 360) % 360 % 180 != 0
            return VideoSourceInfo(
                width = (if (rotated) rawHeight else rawWidth).coerceAtLeast(1),
                height = (if (rotated) rawWidth else rawHeight).coerceAtLeast(1),
                frameCount = count,
                frameRate = measuredFps.coerceIn(1.0, 240.0),
                durationUs = durationUs,
                rotationDegrees = rotation,
                sizeBytes = size,
                mimeType = mime,
                bitrate = bitrate,
                colorStandard = colorStandard,
                colorTransfer = colorTransfer,
                colorRange = colorRange,
                colorHdr = hdr,
                codecProfile = profile
            )
        } finally {
            extractor.release()
        }
    }

    private fun optionalInt(format: MediaFormat, key: String): Int? =
        if (format.containsKey(key)) runCatching { format.getInteger(key) }.getOrNull() else null
}

/**
 * Sequential, low-resolution video preview decoder.
 *
 * Playback consumes frames from a single MediaCodec session in presentation
 * order. A timeline seek repositions the extractor to the preceding sync
 * sample and decodes forward to the requested timestamp, instead of asking
 * MediaMetadataRetriever to perform an expensive random seek for every frame.
 */
class VideoPreviewDecoder(
    private val context: Context,
    private val uri: Uri,
    private val rotationDegrees: Int,
    sourceWidth: Int,
    sourceHeight: Int,
    maxDimension: Int
) : Closeable {
    private val mutex = Mutex()
    private val outputScale = (
        maxDimension.toFloat() /
            max(sourceWidth, sourceHeight).coerceAtLeast(1)
        ).coerceIn(0.125f, 1f)
    private var decoder: SequentialVideoFrameDecoder? = null
    private var nextFrameIndex = 0
    private var closed = false
    private var timelineAttempted = false
    @Volatile private var sourceTimeline: VideoFrameTimeline? = null
    private val timelineScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

    suspend fun frameAt(index: Int, fps: Double): Bitmap = mutex.withLock {
        check(!closed) { "Video preview decoder is closed." }
        // Codec setup is lazy so opening a project does not block the UI thread.
        val activeDecoder = decoder ?: SequentialVideoFrameDecoder(
            context = context,
            uri = uri,
            rotationDegrees = rotationDegrees,
            outputScale = outputScale
        ).also { decoder = it }
        val safeIndex = index.coerceAtLeast(0)
        if (safeIndex != nextFrameIndex) {
            // Start exact VFR indexing in the background. Never make a scrub
            // wait for a full-file scan: use the nominal-rate estimate until
            // the exact timestamp table becomes available.
            if (!timelineAttempted) {
                timelineAttempted = true
                timelineScope.launch {
                    sourceTimeline = runCatching { VideoFrameTimeline.read(context, uri) }.getOrNull()
                }
            }
            val timeUs = sourceTimeline?.presentationTimeUsForFrame(safeIndex)
                ?: (safeIndex * 1_000_000.0 / fps.coerceAtLeast(1.0)).toLong()
            activeDecoder.seekTo(timeUs)
        }
        val bitmap = activeDecoder.nextFrame()
            ?: error("Unable to decode video preview frame ${safeIndex + 1}.")
        nextFrameIndex = safeIndex + 1
        bitmap
    }

    override fun close() {
        if (!closed) {
            closed = true
            timelineScope.cancel()
            decoder?.close()
            decoder = null
        }
    }
}

/**
 * Stateful sequential decoder for reconstruction. Every compressed video
 * sample is decoded in presentation order; no timestamp seeking or frame
 * sampling is performed in this path.
 */
class SequentialVideoFrameDecoder(
    context: Context,
    uri: Uri,
    private val rotationDegrees: Int,
    private val outputScale: Float = 1f
) : Closeable {
    private val extractor = MediaExtractor()
    private val decoder: MediaCodec
    private val info = MediaCodec.BufferInfo()
    private var inputEnded = false
    private var outputEnded = false
    private var closed = false
    private var discardBeforePresentationTimeUs: Long? = null

    init {
        setExtractorDataSource(context, uri, extractor)
        var selectedFormat: MediaFormat? = null
        for (i in 0 until extractor.trackCount) {
            val candidate = extractor.getTrackFormat(i)
            if (candidate.getString(MediaFormat.KEY_MIME)?.startsWith("video/") == true) {
                extractor.selectTrack(i)
                selectedFormat = candidate
                break
            }
        }
        val format = requireNotNull(selectedFormat) { "No video track was found." }
        val mime = requireNotNull(format.getString(MediaFormat.KEY_MIME))
        val width = runCatching { format.getInteger(MediaFormat.KEY_WIDTH) }.getOrDefault(0)
        val height = runCatching { format.getInteger(MediaFormat.KEY_HEIGHT) }.getOrDefault(0)
        val fps = runCatching { format.getInteger(MediaFormat.KEY_FRAME_RATE).toDouble() }.getOrNull()
        val selection = VideoDecoderSelector.select(
            mime = mime,
            width = width,
            height = height,
            frameRate = fps,
            policy = VideoDecoderSelector.Policy(
                allowSoftware = true,
                allowSoftwareOnlyWhenHardwareSlow = false,
                // This decoder is consumed synchronously by the editor timeline.
                // Keep the legacy dequeue path for API 26/27 stability.
                preferAsync = false
            )
        )
        var configured: MediaCodec? = null
        var lastFailure: Exception? = null
        for (candidate in selection.candidates) {
            var attempt: MediaCodec? = null
            try {
                attempt = MediaCodec.createByCodecName(candidate.codecName)
                attempt.configure(format, null, null, 0)
                attempt.start()
                check(validateFirstFrame(attempt, extractor)) {
                    "Decoder ${candidate.codecName} started but could not produce a usable YUV frame."
                }
                configured = attempt
                break
            } catch (failure: Exception) {
                lastFailure = failure
                runCatching { attempt?.stop() }
                runCatching { attempt?.release() }
            }
        }
        if (configured == null) {
            // Preserve Android's platform codec selection as a final fallback
            // for vendors whose codec capability table is incomplete.
            var fallbackCodec: MediaCodec? = null
            try {
                val created = MediaCodec.createDecoderByType(mime)
                fallbackCodec = created
                created.configure(format, null, null, 0)
                created.start()
                check(validateFirstFrame(created, extractor)) {
                    "The platform decoder started but could not produce a usable YUV frame."
                }
                configured = created
            } catch (fallback: Exception) {
                runCatching { fallbackCodec?.stop() }
                runCatching { fallbackCodec?.release() }
                runCatching { extractor.release() }
                lastFailure?.let(fallback::addSuppressed)
                throw fallback
            }
        }
        decoder = requireNotNull(configured)
    }

    /**
     * A codec is not considered usable merely because configure/start succeeded.
     * Decode one real frame, verify that it exposes a YUV Image supported by the
     * tracking path, then rewind both sides before normal use. This catches
     * vendor codecs that start successfully but fail on their first samples.
     */
    private fun validateFirstFrame(codec: MediaCodec, source: MediaExtractor): Boolean {
        val bufferInfo = MediaCodec.BufferInfo()
        var inputEnded = false
        var usableFrame = false
        val deadline = SystemClock.elapsedRealtime() + 3_000L

        try {
            while (!usableFrame && SystemClock.elapsedRealtime() < deadline) {
                if (!inputEnded) {
                    val inputIndex = codec.dequeueInputBuffer(10_000L)
                    if (inputIndex >= 0) {
                        val input = codec.getInputBuffer(inputIndex)
                            ?: error("Decoder returned an empty input buffer during validation.")
                        input.clear()
                        val sampleSize = source.readSampleData(input, 0)
                        if (sampleSize < 0) {
                            codec.queueInputBuffer(inputIndex, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            inputEnded = true
                        } else {
                            codec.queueInputBuffer(
                                inputIndex, 0, sampleSize, source.sampleTime.coerceAtLeast(0L), 0
                            )
                            source.advance()
                        }
                    }
                }

                val outputIndex = codec.dequeueOutputBuffer(bufferInfo, 10_000L)
                if (outputIndex >= 0) {
                    val eos = bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0
                    val image = if (bufferInfo.size > 0) {
                        runCatching { codec.getOutputImage(outputIndex) }.getOrNull()
                    } else null
                    val imageFormat = try {
                        image?.format
                    } finally {
                        runCatching { image?.close() }
                    }
                    usableFrame = imageFormat == ImageFormat.YUV_420_888 ||
                        imageFormat == ImageFormat.YUV_422_888 ||
                        imageFormat == ImageFormat.YUV_444_888
                    codec.releaseOutputBuffer(outputIndex, false)
                    if (eos && !usableFrame) break
                }
            }
        } finally {
            // The validation decode must not consume the first frame presented
            // by the editor. Reset the codec and extractor for the real pass.
            runCatching { codec.flush() }
            runCatching { source.seekTo(0L, MediaExtractor.SEEK_TO_PREVIOUS_SYNC) }
        }
        return usableFrame
    }

    /**
     * Repositions decoding to a requested presentation timestamp. The
     * extractor seeks to the preceding keyframe and decoded frames before
     * the requested timestamp are discarded by nextFrame().
     */
    fun seekTo(timeUs: Long) {
        check(!closed) { "Video tracking decoder is closed." }
        val targetUs = timeUs.coerceAtLeast(0L)
        decoder.flush()
        extractor.seekTo(targetUs, MediaExtractor.SEEK_TO_PREVIOUS_SYNC)
        inputEnded = false
        outputEnded = false
        discardBeforePresentationTimeUs = targetUs
    }

    suspend fun nextFrame(): Bitmap? {
        check(!closed) { "Video tracking decoder is closed." }
        while (!outputEnded) {
            currentCoroutineContext().ensureActive()
            if (!inputEnded) {
                val inputIndex = decoder.dequeueInputBuffer(10_000)
                if (inputIndex >= 0) {
                    val input = decoder.getInputBuffer(inputIndex)
                        ?: error("Video decoder returned an empty input buffer.")
                    input.clear()
                    val size = extractor.readSampleData(input, 0)
                    if (size < 0) {
                        decoder.queueInputBuffer(inputIndex, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                        inputEnded = true
                    } else {
                        decoder.queueInputBuffer(inputIndex, 0, size, extractor.sampleTime.coerceAtLeast(0L), 0)
                        extractor.advance()
                    }
                }
            }
            val outputIndex = decoder.dequeueOutputBuffer(info, 10_000)
            when {
                outputIndex >= 0 -> {
                    val eos = info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0
                    val targetUs = discardBeforePresentationTimeUs
                    val isAtRequestedTime = targetUs == null || info.presentationTimeUs >= targetUs
                    val bitmap = try {
                        if (info.size > 0 && isAtRequestedTime) {
                            val image = decoder.getOutputImage(outputIndex)
                                ?: error("This device's decoder cannot expose YUV frames for tracking.")
                            image.toArgbBitmap(outputScale)
                        } else null
                    } finally {
                        // Always return the codec buffer, including when a device
                        // exposes an unsupported output format or conversion fails.
                        decoder.releaseOutputBuffer(outputIndex, false)
                    }
                    if (eos) outputEnded = true
                    if (bitmap != null) {
                        discardBeforePresentationTimeUs = null
                        return rotateIfNeeded(bitmap, rotationDegrees)
                    }
                }
                outputIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> Unit
                outputIndex == MediaCodec.INFO_TRY_AGAIN_LATER -> Unit
            }
        }
        return null
    }

    override fun close() {
        if (closed) return
        closed = true
        runCatching { decoder.stop() }
        runCatching { decoder.release() }
        runCatching { extractor.release() }
    }
}

private fun rotateIfNeeded(bitmap: Bitmap, degrees: Int): Bitmap {
    val rotation = ((degrees % 360) + 360) % 360
    if (rotation == 0) return bitmap
    val matrix = Matrix().apply { postRotate(rotation.toFloat()) }
    val result = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
    if (result !== bitmap) bitmap.recycle()
    return result
}

private fun Image.toArgbBitmap(outputScale: Float): Bitmap {
    try {
        val chromaSubsample = when (format) {
            ImageFormat.YUV_420_888 -> 2 to 2
            ImageFormat.YUV_422_888 -> 2 to 1
            ImageFormat.YUV_444_888 -> 1 to 1
            else -> error("Unsupported decoded video pixel format: $format")
        }
        val crop = cropRect
        val sourceWidth = crop.width()
        val sourceHeight = crop.height()
        val scale = outputScale.coerceIn(0.125f, 1f)
        val width = (sourceWidth * scale).toInt().coerceAtLeast(1)
        val height = (sourceHeight * scale).toInt().coerceAtLeast(1)
        val yPlane = planes[0]
        val uPlane = planes[1]
        val vPlane = planes[2]
        val yBuffer = yPlane.buffer.duplicate()
        val uBuffer = uPlane.buffer.duplicate()
        val vBuffer = vPlane.buffer.duplicate()
        val yStart = yBuffer.position()
        val uStart = uBuffer.position()
        val vStart = vBuffer.position()
        val chromaWidth = chromaSubsample.first
        val chromaHeight = chromaSubsample.second
        val rowPixels = IntArray(width)
        val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        try {
            // Sample at output resolution. This avoids copying the entire source
            // YUV planes and allocating a second full-frame ARGB IntArray.
            for (y in 0 until height) {
                val sy = crop.top + (y.toLong() * sourceHeight / height).toInt()
                val yRow = yStart + sy * yPlane.rowStride
                val chromaRowU = uStart + (sy / chromaHeight) * uPlane.rowStride
                val chromaRowV = vStart + (sy / chromaHeight) * vPlane.rowStride
                for (x in 0 until width) {
                    val sx = crop.left + (x.toLong() * sourceWidth / width).toInt()
                    val yy = yBuffer.get(yRow + sx * yPlane.pixelStride).toInt() and 255
                    val uvx = sx / chromaWidth
                    val u = (uBuffer.get(chromaRowU + uvx * uPlane.pixelStride).toInt() and 255) - 128
                    val v = (vBuffer.get(chromaRowV + uvx * vPlane.pixelStride).toInt() and 255) - 128
                    val luminance = max(0, yy - 16)
                    val red = ((298 * luminance + 409 * v + 128) shr 8).coerceIn(0, 255)
                    val green = ((298 * luminance - 100 * u - 208 * v + 128) shr 8).coerceIn(0, 255)
                    val blue = ((298 * luminance + 516 * u + 128) shr 8).coerceIn(0, 255)
                    rowPixels[x] = (0xff shl 24) or (red shl 16) or (green shl 8) or blue
                }
                bitmap.setPixels(rowPixels, 0, width, 0, y, width, 1)
            }
            return bitmap
        } catch (failure: Exception) {
            bitmap.recycle()
            throw failure
        }
    } finally {
        close()
    }
}
