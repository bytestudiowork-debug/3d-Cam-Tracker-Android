package com.trackstudio.app.data.io

import android.content.Context
import android.media.MediaCodecList
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.provider.OpenableColumns
import kotlin.math.ceil

/** Bounded, API-26+ video probe kept independent from image-sequence import. */
object VideoImportProbe {
    private const val HEAD_LIMIT = 601
    private const val TAIL_LIMIT = 601
    private const val TAIL_BACKOFF_FRAMES = 120L

    fun probe(context: Context, uri: Uri): VideoSourceInfo {
        var width = 0
        var height = 0
        var rotation = 0
        var durationUs = 0L
        val retriever = MediaMetadataRetriever()
        try {
            runCatching {
                setRetrieverDataSource(context, uri, retriever)
                width = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)?.toIntOrNull() ?: 0
                height = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)?.toIntOrNull() ?: 0
                rotation = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION)?.toIntOrNull() ?: 0
                durationUs = (retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull() ?: 0L) * 1000L
            }
        } finally { runCatching { retriever.release() } }

        val extractor = MediaExtractor()
        try {
            setExtractorDataSource(context, uri, extractor)
            val codecs = runCatching {
                MediaCodecList(MediaCodecList.ALL_CODECS).codecInfos.toList()
            }.getOrElse { MediaCodecList(MediaCodecList.REGULAR_CODECS).codecInfos.toList() }

            var videoIndex = -1
            var videoFormat: MediaFormat? = null
            var audioFormat: MediaFormat? = null
            for (index in 0 until extractor.trackCount) {
                val candidate = runCatching { extractor.getTrackFormat(index) }.getOrNull() ?: continue
                val mime = runCatching { candidate.getString(MediaFormat.KEY_MIME) }.getOrNull() ?: continue
                if (mime.startsWith("video/", true) && videoIndex < 0) {
                    val decodable = codecs.any { info ->
                        !info.isEncoder && !info.name.contains(".secure", true) &&
                            info.supportedTypes.any { it.equals(mime, true) }
                    }
                    if (decodable) { videoIndex = index; videoFormat = candidate }
                } else if (mime.startsWith("audio/", true) && audioFormat == null) {
                    audioFormat = candidate
                }
            }
            check(videoIndex >= 0 && videoFormat != null) {
                "This video has no supported video track or decoder."
            }
            val format = requireNotNull(videoFormat)
            val mime = format.getString(MediaFormat.KEY_MIME)
            if (width <= 0) width = safeInt(format, MediaFormat.KEY_WIDTH) ?: 0
            if (height <= 0) height = safeInt(format, MediaFormat.KEY_HEIGHT) ?: 0
            if (durationUs <= 0L) durationUs = safeLong(format, MediaFormat.KEY_DURATION) ?: 0L

            val nominalFps = safeDouble(format, MediaFormat.KEY_FRAME_RATE)?.takeIf { it > 0.0 } ?: 30.0
            val fallbackInterval = (1_000_000.0 / nominalFps).toLong().coerceAtLeast(1L)
            val intervalUs: Long
            val firstPts: Long
            val lastPts: Long
            extractor.selectTrack(videoIndex)
            val head = ArrayList<Long>(HEAD_LIMIT)
            while (head.size < HEAD_LIMIT && extractor.sampleTrackIndex == videoIndex) {
                val pts = extractor.sampleTime
                if (pts >= 0L) head.add(pts)
                if (!extractor.advance()) break
            }
            check(head.isNotEmpty()) { "The video stream contains no readable samples." }
            firstPts = head.first()
            intervalUs = medianPositiveDelta(head) ?: fallbackInterval

            // The duration metadata is normally available. Only seek near the tail
            // when it is valid; otherwise keep the bounded head estimate instead
            // of accidentally scanning an entire long file from timestamp zero.
            var tailLast = -1L
            var tailReachedEnd = false
            if (durationUs > 0L) {
                val tailTarget = (durationUs - TAIL_BACKOFF_FRAMES * intervalUs).coerceAtLeast(0L)
                extractor.seekTo(tailTarget, MediaExtractor.SEEK_TO_CLOSEST_SYNC)
                if (extractor.sampleTime < 0L) {
                    extractor.seekTo(0L, MediaExtractor.SEEK_TO_CLOSEST_SYNC)
                }
                var tailSamples = 0
                while (tailSamples < TAIL_LIMIT && extractor.sampleTrackIndex == videoIndex) {
                    val pts = extractor.sampleTime
                    if (pts > tailLast) tailLast = pts
                    tailSamples++
                    if (!extractor.advance()) {
                        tailReachedEnd = true
                        break
                    }
                }
            }
            // A capped tail walk is not proof that the last sample was reached.
            // Keep container duration unless the extractor actually reached EOS.
            lastPts = if (tailReachedEnd && tailLast >= firstPts) tailLast else head.last()
            val measuredDuration = (lastPts - firstPts + intervalUs).coerceAtLeast(intervalUs)
            if (tailReachedEnd || durationUs <= 0L) durationUs = measuredDuration
            // Bounded estimate: exact VFR PTS are loaded by VideoFrameTimeline on demand.
            val frameCount = estimatedFrameCount(durationUs, intervalUs)

            val sizeBytes = runCatching {
                context.contentResolver.query(uri, arrayOf(OpenableColumns.SIZE), null, null, null)?.use { cursor ->
                    val col = cursor.getColumnIndex(OpenableColumns.SIZE)
                    if (col >= 0 && cursor.moveToFirst() && !cursor.isNull(col)) cursor.getLong(col) else 0L
                } ?: 0L
            }.getOrDefault(0L)
            val transfer = safeInt(format, MediaFormat.KEY_COLOR_TRANSFER)
            val standard = safeInt(format, MediaFormat.KEY_COLOR_STANDARD)
            val range = safeInt(format, MediaFormat.KEY_COLOR_RANGE)
            val normalizedRotation = ((rotation % 360) + 360) % 360
            val rotated = normalizedRotation == 90 || normalizedRotation == 270
            return VideoSourceInfo(
                width = (if (rotated) height else width).coerceAtLeast(1),
                height = (if (rotated) width else height).coerceAtLeast(1),
                frameCount = frameCount,
                frameRate = (1_000_000.0 / intervalUs.toDouble()).coerceIn(1.0, 240.0),
                durationUs = durationUs,
                rotationDegrees = normalizedRotation,
                sizeBytes = sizeBytes,
                mimeType = mime,
                bitrate = safeInt(format, MediaFormat.KEY_BIT_RATE),
                colorStandard = standard,
                colorTransfer = transfer,
                colorRange = range,
                colorHdr = transfer == MediaFormat.COLOR_TRANSFER_ST2084 || transfer == MediaFormat.COLOR_TRANSFER_HLG,
                codecProfile = safeInt(format, MediaFormat.KEY_PROFILE),
                hasAudio = audioFormat != null,
                audioSampleRate = audioFormat?.let { safeInt(it, MediaFormat.KEY_SAMPLE_RATE) },
                audioChannelCount = audioFormat?.let { safeInt(it, MediaFormat.KEY_CHANNEL_COUNT) },
                frameIntervalUs = intervalUs,
                frameCountEstimated = true
            )
        } finally { runCatching { extractor.release() } }
    }

    internal fun medianPositiveDelta(values: List<Long>): Long? {
        if (values.size < 3) return null
        val deltas = values.zipWithNext { a, b -> b - a }.filter { it > 0L }.sorted()
        return deltas.getOrNull(deltas.size / 2)
    }

    internal fun estimatedFrameCount(durationUs: Long, intervalUs: Long): Int {
        val safeDuration = durationUs.coerceAtLeast(1L)
        val safeInterval = intervalUs.coerceAtLeast(1L)
        return ceil(safeDuration.toDouble() / safeInterval.toDouble())
            .toLong().coerceIn(1L, Int.MAX_VALUE.toLong()).toInt()
    }

    private fun safeInt(format: MediaFormat, key: String): Int? =
        if (format.containsKey(key)) runCatching { format.getInteger(key) }.getOrNull() else null
    private fun safeLong(format: MediaFormat, key: String): Long? =
        if (format.containsKey(key)) runCatching { format.getLong(key) }.getOrNull() else null
    private fun safeDouble(format: MediaFormat, key: String): Double? {
        if (!format.containsKey(key)) return null
        return runCatching { format.getInteger(key).toDouble() }.getOrNull()
            ?: runCatching { format.getFloat(key).toDouble() }.getOrNull()
    }
}
