package com.trackstudio.app.data.io

import android.content.Context
import android.net.Uri
import android.media.MediaExtractor
import android.media.MediaFormat
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import java.io.File
import java.io.FileOutputStream

/** Copies a video with a temporary share grant into durable app-owned project media. */
object VideoProjectMediaStore {
    suspend fun copyIntoProject(context: Context, projectId: String, source: VideoImportSource, displayName: String): Uri {
        val root = context.getExternalFilesDir(null) ?: context.filesDir
        val directory = File(File(root, "projects/$projectId"), "video")
        check(directory.exists() || directory.mkdirs()) { "Could not create the project video folder." }
        val safeName = displayName.substringAfterLast('/').substringAfterLast('\\')
            .replace(Regex("[^A-Za-z0-9._-]"), "_").take(100).ifBlank { "source.mp4" }
        val extension = Regex("\\.[A-Za-z0-9]{1,8}$").find(safeName)?.value ?: ".mp4"
        val destination = File(directory, "source$extension")
        val partial = File(directory, "source$extension.partial")
        partial.delete()
        try {
            source.openInputStream(context).use { input ->
                FileOutputStream(partial).use { output ->
                    val buffer = ByteArray(256 * 1024)
                    while (true) {
                        currentCoroutineContext().ensureActive()
                        val count = input.read(buffer)
                        if (count < 0) break
                        if (count > 0) output.write(buffer, 0, count)
                    }
                    output.flush()
                    output.fd.sync()
                }
            }
            check(partial.length() > 0L) { "The selected video is empty." }
            if (destination.exists()) check(destination.delete()) { "Could not replace the project's previous video copy." }
            check(partial.renameTo(destination)) { "Could not finish saving the video into the project." }
            try {
                verifyCopiedVideo(destination)
            } catch (failure: Exception) {
                destination.delete()
                throw failure
            }
            return Uri.fromFile(destination)
        } catch (error: Exception) {
            partial.delete()
            throw error
        }
    }

    /** Re-open the completed copy before project metadata is allowed to reference it. */
    private fun verifyCopiedVideo(file: File) {
        val extractor = MediaExtractor()
        try {
            extractor.setDataSource(file.absolutePath)
            var videoTrack = -1
            for (index in 0 until extractor.trackCount) {
                val format = extractor.getTrackFormat(index)
                if (format.getString(MediaFormat.KEY_MIME)?.startsWith("video/") == true) {
                    videoTrack = index
                    break
                }
            }
            check(videoTrack >= 0) { "The saved copy does not contain a video track." }
            extractor.selectTrack(videoTrack)
            check(extractor.sampleTime >= 0L) { "The saved video copy contains no readable frames." }
        } finally {
            runCatching { extractor.release() }
        }
    }
}
