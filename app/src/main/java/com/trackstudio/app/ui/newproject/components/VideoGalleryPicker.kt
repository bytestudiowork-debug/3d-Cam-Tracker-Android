package com.trackstudio.app.ui.newproject.components

import android.Manifest
import android.content.ContentUris
import android.content.Context
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.provider.MediaStore
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Divider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

private data class DeviceVideo(val uri: Uri, val name: String, val width: Int, val height: Int, val durationMs: Long, val sizeBytes: Long)

@Composable
fun VideoGalleryPickerDialog(onDismiss: () -> Unit, onVideoSelected: (Uri) -> Unit) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var videos by remember { mutableStateOf<List<DeviceVideo>>(emptyList()) }
    var loading by remember { mutableStateOf(true) }
    var error by remember { mutableStateOf<String?>(null) }

    fun requestedPermissions(): Array<String> = when {
        Build.VERSION.SDK_INT >= 34 -> arrayOf(Manifest.permission.READ_MEDIA_VIDEO, Manifest.permission.READ_MEDIA_VISUAL_USER_SELECTED)
        Build.VERSION.SDK_INT >= 33 -> arrayOf(Manifest.permission.READ_MEDIA_VIDEO)
        else -> arrayOf(Manifest.permission.READ_EXTERNAL_STORAGE)
    }
    fun hasVideoPermission(): Boolean = when {
        Build.VERSION.SDK_INT >= 34 ->
            ContextCompat.checkSelfPermission(context, Manifest.permission.READ_MEDIA_VIDEO) == PackageManager.PERMISSION_GRANTED ||
                ContextCompat.checkSelfPermission(context, Manifest.permission.READ_MEDIA_VISUAL_USER_SELECTED) == PackageManager.PERMISSION_GRANTED
        Build.VERSION.SDK_INT >= 33 ->
            ContextCompat.checkSelfPermission(context, Manifest.permission.READ_MEDIA_VIDEO) == PackageManager.PERMISSION_GRANTED
        else -> ContextCompat.checkSelfPermission(context, Manifest.permission.READ_EXTERNAL_STORAGE) == PackageManager.PERMISSION_GRANTED
    }
    val loadVideos: () -> Unit = {
        scope.launch {
            loading = true
            error = null
            try { videos = withContext(Dispatchers.IO) { queryDeviceVideos(context) } }
            catch (failure: Exception) { error = failure.message ?: "Unable to read videos on this device." }
            finally { loading = false }
        }
    }
    val permissionLauncher = rememberLauncherForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { result ->
        if (result.values.any { it } || hasVideoPermission()) loadVideos()
        else { loading = false; error = "Video library permission was not granted. Use Choose Video File to select without library access." }
    }
    LaunchedEffect(Unit) {
        if (hasVideoPermission()) loadVideos() else permissionLauncher.launch(requestedPermissions())
    }

    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Device Videos") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                if (loading) {
                    CircularProgressIndicator()
                    Text("Loading videos…", style = MaterialTheme.typography.bodyMedium)
                } else if (error != null) {
                    Text(error.orEmpty(), color = MaterialTheme.colorScheme.error)
                } else if (videos.isEmpty()) {
                    Text("No videos were found in the device media library.")
                } else {
                    LazyColumn(modifier = Modifier.heightIn(max = 380.dp)) {
                        items(videos, key = { it.uri.toString() }) { video ->
                            Column(Modifier.fillMaxWidth().clickable { onVideoSelected(video.uri) }.padding(vertical = 9.dp)) {
                                Text(video.name, style = MaterialTheme.typography.bodyLarge)
                                val resolution = if (video.width > 0 && video.height > 0) "${video.width} × ${video.height}" else "Resolution unavailable"
                                Text("$resolution  •  ${formatDuration(video.durationMs)}  •  ${formatSize(video.sizeBytes)}",
                                    style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                            }
                            Divider()
                        }
                    }
                }
            }
        },
        confirmButton = { TextButton(onClick = onDismiss) { Text("Close") } },
        dismissButton = {
            if (!loading && error != null) TextButton(onClick = { permissionLauncher.launch(requestedPermissions()) }) { Text("Retry") }
        }
    )
}

private fun queryDeviceVideos(context: Context): List<DeviceVideo> {
    val resolver = context.contentResolver
    val collection = MediaStore.Video.Media.EXTERNAL_CONTENT_URI
    val projection = arrayOf(MediaStore.Video.Media._ID, MediaStore.Video.Media.DISPLAY_NAME,
        MediaStore.Video.Media.WIDTH, MediaStore.Video.Media.HEIGHT, MediaStore.Video.Media.DURATION, MediaStore.Video.Media.SIZE)
    val videos = ArrayList<DeviceVideo>()
    resolver.query(collection, projection, null, null, "${MediaStore.Video.Media.DATE_ADDED} DESC")?.use { cursor ->
        val idCol = cursor.getColumnIndexOrThrow(MediaStore.Video.Media._ID)
        val nameCol = cursor.getColumnIndex(MediaStore.Video.Media.DISPLAY_NAME)
        val widthCol = cursor.getColumnIndex(MediaStore.Video.Media.WIDTH)
        val heightCol = cursor.getColumnIndex(MediaStore.Video.Media.HEIGHT)
        val durationCol = cursor.getColumnIndex(MediaStore.Video.Media.DURATION)
        val sizeCol = cursor.getColumnIndex(MediaStore.Video.Media.SIZE)
        while (cursor.moveToNext()) {
            val id = cursor.getLong(idCol)
            videos += DeviceVideo(ContentUris.withAppendedId(collection, id),
                if (nameCol >= 0) cursor.getString(nameCol) ?: "Video" else "Video",
                if (widthCol >= 0) cursor.getInt(widthCol) else 0,
                if (heightCol >= 0) cursor.getInt(heightCol) else 0,
                if (durationCol >= 0) cursor.getLong(durationCol) else 0L,
                if (sizeCol >= 0) cursor.getLong(sizeCol) else 0L)
        }
    }
    return videos
}
private fun formatDuration(ms: Long): String {
    val s = ms.coerceAtLeast(0L) / 1000L
    return if (s >= 3600L) "%d:%02d:%02d".format(s / 3600L, (s % 3600L) / 60L, s % 60L)
    else "%d:%02d".format(s / 60L, s % 60L)
}
private fun formatSize(bytes: Long): String =
    if (bytes <= 0L) "Size unknown" else if (bytes < 1024L * 1024L) "${bytes / 1024L} KB" else "%.1f MB".format(bytes / (1024.0 * 1024.0))
