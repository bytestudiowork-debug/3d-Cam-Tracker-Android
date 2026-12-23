package com.trackstudio.app.data.io

import android.content.Context
import android.net.Uri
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
            return Uri.fromFile(destination)
        } catch (error: Exception) {
            partial.delete()
            throw error
        }
    }
}
