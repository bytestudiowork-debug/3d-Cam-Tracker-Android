package com.trackstudio.app.data.io

import android.content.Context
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import androidx.media3.common.MediaItem
import androidx.media3.common.MimeTypes
import androidx.media3.common.util.UnstableApi
import androidx.media3.effect.Presentation
import androidx.media3.transformer.Composition
import androidx.media3.transformer.EditedMediaItem
import androidx.media3.transformer.Effects
import androidx.media3.transformer.ExportException
import androidx.media3.transformer.ExportResult
import androidx.media3.transformer.ProgressHolder
import androidx.media3.transformer.Transformer
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import java.io.File

/**
 * Builds a lower-resolution H.264/AAC MP4 for surface-backed editor playback.
 * The original source remains authoritative for frame-accurate analysis.
 *
 * Transformer owns decode, GPU scaling, encode and MP4 muxing. Output is first
 * written to a .partial.mp4 file and is only made visible after extractor
 * validation succeeds.
 */
@OptIn(UnstableApi::class)
class VideoMp4ProxyGenerator(context: Context) {
    private val appContext = context.applicationContext

    suspend fun generate(
        sourceUri: Uri,
        outputFile: File,
        targetHeight: Int = 720,
        hasAudio: Boolean,
        onProgress: (Int) -> Unit = {}
    ): File = withContext(Dispatchers.Main.immediate) {
        require(targetHeight in 240..2160) { "Unsupported MP4 proxy height." }
        val parent = outputFile.parentFile
            ?: error("The MP4 proxy output must have a parent directory.")
        check(parent.exists() || parent.mkdirs()) { "Could not create the MP4 proxy directory." }

        val partial = File(parent, outputFile.nameWithoutExtension + ".partial.mp4")
        partial.delete()
        var completed = false
        var transformer: Transformer? = null
        var listener: Transformer.Listener? = null

        try {
            val completion = CompletableDeferred<Throwable?>()
            val callback = object : Transformer.Listener {
                override fun onCompleted(composition: Composition, exportResult: ExportResult) {
                    completion.complete(null)
                }

                override fun onError(
                    composition: Composition,
                    exportResult: ExportResult,
                    exportException: ExportException
                ) {
                    completion.complete(exportException)
                }
            }
            listener = callback
            val activeTransformer = Transformer.Builder(appContext)
                .setVideoMimeType(MimeTypes.VIDEO_H264)
                .setAudioMimeType(MimeTypes.AUDIO_AAC)
                .addListener(callback)
                .build()
            transformer = activeTransformer

            val effects = Effects(
                emptyList(),
                listOf(Presentation.createForHeight(targetHeight))
            )
            val editedItem = EditedMediaItem.Builder(MediaItem.fromUri(sourceUri))
                .setEffects(effects)
                .setRemoveAudio(!hasAudio)
                .build()

            activeTransformer.start(editedItem, partial.absolutePath)
            while (!completion.isCompleted) {
                val holder = ProgressHolder()
                if (runCatching { activeTransformer.getProgress(holder) }.getOrDefault(
                        Transformer.PROGRESS_STATE_NOT_STARTED
                    ) == Transformer.PROGRESS_STATE_AVAILABLE
                ) {
                    onProgress(holder.progress.coerceIn(0, 99))
                }
                delay(250L)
            }
            completion.await()?.let { throw it }

            check(isValidProxy(partial, hasAudio)) {
                "The transcoder finished, but the MP4 proxy failed media validation."
            }
            if (outputFile.exists()) {
                check(outputFile.delete()) { "Could not replace the previous MP4 proxy." }
            }
            check(partial.renameTo(outputFile)) { "Could not atomically finish the MP4 proxy." }
            completed = true
            onProgress(100)
            outputFile
        } finally {
            listener?.let { runCatching { transformer?.removeListener(it) } }
            if (!completed) runCatching { transformer?.cancel() }
            if (!completed) partial.delete()
        }
    }

    companion object {
        /** Re-opens a completed proxy and checks that required tracks have samples. */
        fun isValidProxy(file: File, hasAudio: Boolean): Boolean {
            if (!file.isFile || file.length() <= 0L) return false
            val extractor = MediaExtractor()
            return try {
                extractor.setDataSource(file.absolutePath)
                var videoTrack = -1
                var audioTrack = -1
                var width = 0
                var height = 0
                for (index in 0 until extractor.trackCount) {
                    val format = extractor.getTrackFormat(index)
                    when (format.getString(MediaFormat.KEY_MIME)?.substringBefore('/') ) {
                        "video" -> {
                            videoTrack = index
                            width = runCatching { format.getInteger(MediaFormat.KEY_WIDTH) }.getOrDefault(0)
                            height = runCatching { format.getInteger(MediaFormat.KEY_HEIGHT) }.getOrDefault(0)
                        }
                        "audio" -> audioTrack = index
                    }
                }
                if (videoTrack < 0 || width <= 0 || height <= 0 || (hasAudio && audioTrack < 0)) {
                    return false
                }
                extractor.selectTrack(videoTrack)
                val hasVideoSample = extractor.sampleTime >= 0L
                if (!hasVideoSample) return false
                if (hasAudio) {
                    val audioExtractor = MediaExtractor()
                    try {
                        audioExtractor.setDataSource(file.absolutePath)
                        audioExtractor.selectTrack(audioTrack)
                        if (audioExtractor.sampleTime < 0L) return false
                    } finally {
                        runCatching { audioExtractor.release() }
                    }
                }
                true
            } catch (_: Exception) {
                false
            } finally {
                runCatching { extractor.release() }
            }
        }
    }
}
