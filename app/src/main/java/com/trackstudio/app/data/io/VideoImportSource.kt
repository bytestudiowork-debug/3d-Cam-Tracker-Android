package com.trackstudio.app.data.io

import android.content.ContentResolver
import android.content.Context
import android.net.Uri
import android.os.ParcelFileDescriptor
import java.io.File
import java.io.FileInputStream
import java.io.InputStream

/**
 * A video source is a stable reference, not an imported copy.
 *
 * Keep this type limited to the three source forms used by the import
 * pipeline. Content Uris are reopened through ContentResolver for each
 * operation so providers that do not grant persistable access can still
 * work for the lifetime of their temporary grant.
 */
sealed class VideoImportSource {
    data class LocalFile(val file: File) : VideoImportSource()
    data class ContentUri(val uri: Uri) : VideoImportSource()
    data class BundledAsset(val assetPath: String) : VideoImportSource()

    fun openInputStream(context: Context): InputStream = when (this) {
        is LocalFile -> FileInputStream(file)
        is ContentUri -> requireNotNull(context.contentResolver.openInputStream(uri)) {
            "The selected video can no longer be opened."
        }
        is BundledAsset -> context.assets.open(assetPath)
    }

    fun openParcelFileDescriptor(context: Context): ParcelFileDescriptor? = when (this) {
        is LocalFile -> ParcelFileDescriptor.open(file, ParcelFileDescriptor.MODE_READ_ONLY)
        is ContentUri -> context.contentResolver.openFileDescriptor(uri, "r")
        is BundledAsset -> null // AssetManager streams are used for bundled media.
    }

    fun stableValue(): String = when (this) {
        is LocalFile -> file.absolutePath
        is ContentUri -> uri.toString()
        is BundledAsset -> assetPath
    }

    companion object {
        fun fromUri(uri: Uri): VideoImportSource =
            if (uri.scheme.equals(ContentResolver.SCHEME_CONTENT, ignoreCase = true)) {
                ContentUri(uri)
            } else if (uri.scheme.equals("file", ignoreCase = true)) {
                LocalFile(File(requireNotNull(uri.path)))
            } else {
                // Providers sometimes return non-content schemes. Treat them
                // as content references only when ContentResolver can open them.
                ContentUri(uri)
            }
    }
}

/**
 * Persistable access is best-effort. Some document providers issue only a
 * temporary grant; callers must still reopen the Uri for every read and
 * surface an access-state error if that grant later expires.
 */
object VideoUriAccess {
    enum class State { AVAILABLE, DENIED, RESTRICTED }

    fun retainReadAccess(context: Context, uri: Uri, grantFlags: Int): State {
        return try {
            context.contentResolver.takePersistableUriPermission(
                uri,
                grantFlags and android.content.Intent.FLAG_GRANT_READ_URI_PERMISSION
            )
            State.AVAILABLE
        } catch (_: SecurityException) {
            // A temporary URI grant may still be valid; verify by opening it.
            verify(context, uri)
        } catch (_: IllegalArgumentException) {
            verify(context, uri)
        } catch (_: UnsupportedOperationException) {
            verify(context, uri)
        }
    }

    fun hasPersistedReadAccess(context: Context, uri: Uri): Boolean {
        if (uri.scheme.equals("file", ignoreCase = true)) return true
        return context.contentResolver.persistedUriPermissions.any { it.uri == uri && it.isReadPermission }
    }

    fun verify(context: Context, uri: Uri): State {
        if (uri.scheme.equals("file", ignoreCase = true)) {
            val file = uri.path?.let(::File) ?: return State.DENIED
            return if (file.isFile && file.canRead()) State.AVAILABLE else State.DENIED
        }
        return try {
            context.contentResolver.openFileDescriptor(uri, "r")?.use { State.AVAILABLE }
                ?: State.DENIED
        } catch (_: SecurityException) {
            State.DENIED
        } catch (_: java.io.FileNotFoundException) {
            State.DENIED
        } catch (_: UnsupportedOperationException) {
            State.RESTRICTED
        } catch (_: Exception) {
            State.RESTRICTED
        }
    }
}
