package com.trackstudio.app.data.io

import android.content.Context
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive

/**
 * Maps Media3's media-position clock to the presentation-ordered frame indices
 * used by the tracking decoders. Unlike frame = time * nominalFps, this remains
 * correct for variable-frame-rate clips and streams with non-zero start PTS.
 */
class VideoFrameTimeline private constructor(
    private val presentationTimesUs: LongArray
) {
    val frameCount: Int get() = presentationTimesUs.size

    /** Returns the frame whose presentation interval contains [positionMs]. */
    fun frameIndexAtPositionMs(positionMs: Long): Int {
        if (presentationTimesUs.isEmpty()) return 0
        val targetUs = presentationTimesUs.first() + positionMs.coerceAtLeast(0L) * 1_000L
        var low = 0
        var high = presentationTimesUs.size
        // upper_bound(target) - 1: select the latest frame whose PTS is not
        // later than the current Media3 playback position.
        while (low < high) {
            val mid = (low + high) ushr 1
            if (presentationTimesUs[mid] <= targetUs) low = mid + 1 else high = mid
        }
        return (low - 1).coerceIn(0, presentationTimesUs.lastIndex)
    }

    /** Media3 seek positions are milliseconds; round up to avoid landing early. */
    fun positionMsForFrame(frameIndex: Int): Long {
        if (presentationTimesUs.isEmpty()) return 0L
        val index = frameIndex.coerceIn(0, presentationTimesUs.lastIndex)
        val relativeUs = (presentationTimesUs[index] - presentationTimesUs.first()).coerceAtLeast(0L)
        return (relativeUs + 999L) / 1_000L
    }

    /** Exact source presentation timestamp for decoder seeks (not a nominal-FPS estimate). */
    fun presentationTimeUsForFrame(frameIndex: Int): Long {
        if (presentationTimesUs.isEmpty()) return 0L
        return presentationTimesUs[frameIndex.coerceIn(0, presentationTimesUs.lastIndex)]
    }

    companion object {
        /** Shared ordering path for extractor results and deterministic unit tests. */
        internal fun fromPresentationTimesUs(timestampsUs: LongArray): VideoFrameTimeline {
            val ordered = timestampsUs.sortedArray()
            check(ordered.isNotEmpty()) { "The video stream contains no timestamped frames." }
            return VideoFrameTimeline(ordered)
        }

        suspend fun read(context: Context, uri: Uri): VideoFrameTimeline {
            val coroutineContext = currentCoroutineContext()
            val extractor = MediaExtractor()
            try {
                setExtractorDataSource(context, uri, extractor)
                var videoTrack = -1
                for (index in 0 until extractor.trackCount) {
                    val format = extractor.getTrackFormat(index)
                    if (format.getString(MediaFormat.KEY_MIME)?.startsWith("video/") == true) {
                        videoTrack = index
                        break
                    }
                }
                check(videoTrack >= 0) { "The selected file does not contain a video stream." }
                extractor.selectTrack(videoTrack)

                // Primitive storage avoids boxing one Long object per sample on
                // long clips. Cancellation is checked throughout the full scan.
                val timestamps = LongTimestampBuffer()
                var samplesRead = 0
                while (extractor.sampleTrackIndex == videoTrack) {
                    if ((samplesRead++ and 0xFF) == 0) coroutineContext.ensureActive()
                    val pts = extractor.sampleTime
                    if (pts >= 0L) timestamps.add(pts)
                    if (!extractor.advance()) break
                }
                coroutineContext.ensureActive()
                // Codec output (and the tracking frame indices) is presentation
                // ordered. Extractor samples may be decode ordered when B-frames
                // are present, so sort PTS before building the lookup table.
                return fromPresentationTimesUs(timestamps.toLongArray())
            } finally {
                extractor.release()
            }
        }
    }
}


/** Compact growable timestamp storage; avoids ArrayList<Long> boxing overhead. */
private class LongTimestampBuffer(initialCapacity: Int = 4096) {
    private var values = LongArray(initialCapacity.coerceAtLeast(16))
    private var count = 0

    fun add(value: Long) {
        if (count == values.size) values = values.copyOf(values.size * 2)
        values[count++] = value
    }

    fun toLongArray(): LongArray = values.copyOf(count)
}
