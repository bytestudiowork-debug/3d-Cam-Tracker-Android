package com.trackstudio.app.ui.newproject.components

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import com.trackstudio.app.ui.common.DesktopButton
import com.trackstudio.app.ui.common.LabeledValueRow
import com.trackstudio.app.ui.common.Panel
import com.trackstudio.app.ui.theme.AccentError
import com.trackstudio.app.ui.theme.AccentWarning
import com.trackstudio.app.ui.theme.TextPrimary
import com.trackstudio.app.ui.theme.TextSecondary
import com.trackstudio.app.util.FileUtils
import com.trackstudio.app.viewmodel.ImportPhase
import com.trackstudio.app.viewmodel.NewProjectEvent
import com.trackstudio.app.viewmodel.NewProjectUiState

@Composable
fun FootagePanel(
    state: NewProjectUiState,
    onEvent: (NewProjectEvent) -> Unit,
    modifier: Modifier = Modifier
) {
    var showVideoGallery by remember { mutableStateOf(false) }
    val videoPicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { videoUri ->
        videoUri ?: return@rememberLauncherForActivityResult
        onEvent(NewProjectEvent.VideoSelected(videoUri))
    }

    val folderPicker =
        rememberLauncherForActivityResult(
            contract =
                ActivityResultContracts.OpenDocumentTree()
        ) { folderUri ->

            folderUri ?: return@rememberLauncherForActivityResult

            onEvent(
                NewProjectEvent.FramesFolderSelected(
                    folderUri
                )
            )
        }

    Panel(
        title = "Footage Import",
        modifier = modifier
    ) {

        Text(
            "Import a video directly or select a folder containing an image sequence. "
                    + "Videos stay in their original format; frames decode as needed "
                    + "for preview and full-resolution tracking.",
            style = MaterialTheme.typography.bodyMedium,
            color = TextPrimary
        )

        Spacer(
            Modifier.height(14.dp)
        )

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            DesktopButton(
                text = when (state.importPhase) {
                    ImportPhase.IDLE, ImportPhase.FAILED -> "Image Sequence Import"
                    ImportPhase.PROBING -> "Reading Frames..."
                    ImportPhase.EXTRACTING_VIDEO -> "Reading Video..."
                    ImportPhase.PROBED -> "Replace Image Sequence"
                },
                enabled = state.importPhase != ImportPhase.PROBING &&
                    state.importPhase != ImportPhase.EXTRACTING_VIDEO,
                onClick = { folderPicker.launch(null) },
                emphasized = true,
                modifier = Modifier.weight(1f)
            )
            DesktopButton(
                text = "Browse Videos",
                enabled = state.importPhase != ImportPhase.PROBING &&
                    state.importPhase != ImportPhase.EXTRACTING_VIDEO,
                onClick = { showVideoGallery = true },
                modifier = Modifier.weight(1f)
            )
        }
        DesktopButton(text = "Choose Video File…",
            enabled = state.importPhase != ImportPhase.PROBING && state.importPhase != ImportPhase.EXTRACTING_VIDEO,
            onClick = { videoPicker.launch(arrayOf("video/*")) })
        if (showVideoGallery) {
            VideoGalleryPickerDialog(onDismiss = { showVideoGallery = false }, onVideoSelected = { uri ->
                showVideoGallery = false
                onEvent(NewProjectEvent.VideoSelected(uri))
            })
        }
        if (state.creationPhase == com.trackstudio.app.viewmodel.CreationPhase.COPYING_VIDEO) {
            Text("Saving shared video into this project…", color = TextSecondary, style = MaterialTheme.typography.bodyMedium)
        }
        if (state.creationPhase == com.trackstudio.app.viewmodel.CreationPhase.FAILED && state.proxyWarning != null) {
            Text(state.proxyWarning, color = AccentError, style = MaterialTheme.typography.bodyMedium)
        }
        if (state.importPhase == ImportPhase.PROBING ||
            state.importPhase == ImportPhase.EXTRACTING_VIDEO) {
            DesktopButton(text = "Cancel Import", onClick = {
                onEvent(NewProjectEvent.CancelImport)
            })
        }

        when (state.importPhase) {

            ImportPhase.PROBING ->
                ProbingProgress(state)

            ImportPhase.EXTRACTING_VIDEO ->
                ExtractionProgress(state)

            ImportPhase.PROBED ->
                FootageSummary(state)

            ImportPhase.FAILED ->
                Text(
                    state.importError
                        ?: "Import failed.",
                    color = AccentError,
                    style =
                        MaterialTheme.typography.bodyMedium,
                    modifier =
                        Modifier.padding(top = 10.dp)
                )

            ImportPhase.IDLE ->
                Unit
        }
    }
}

@Composable
private fun ExtractionProgress(state: NewProjectUiState) {
    val (done, total) = state.extractionProgress
    Column(Modifier.padding(top = 14.dp)) {
        LinearProgressIndicator(
            progress = { if (total <= 0) 0f else (done.toFloat() / total).coerceIn(0f, 1f) },
            modifier = Modifier.fillMaxWidth()
        )
        Text(
            if (total > 0) "Decoded $done / $total frames" else "Decoded $done frames...",
            style = MaterialTheme.typography.bodyMedium,
            color = TextSecondary,
            modifier = Modifier.padding(top = 6.dp)
        )
        if (state.extractionCurrentName.isNotBlank()) {
            Text(state.extractionCurrentName, style = MaterialTheme.typography.bodySmall, color = TextSecondary)
        }
    }
}

@Composable
private fun ProbingProgress(
    state: NewProjectUiState
) {
    val (done, total) =
        state.probingProgress

    Column(
        modifier =
            Modifier.padding(top = 14.dp)
    ) {

        LinearProgressIndicator(
            progress = {
                if (total == 0) {
                    0f
                } else {
                    done.toFloat() / total.toFloat()
                }
            },
            modifier =
                Modifier.fillMaxWidth()
        )

        Text(
            if (state.isVideoSource) {
                "Reading video stream metadata..."
            } else if (total == 0) {
                "Scanning image sequence..."
            } else {
                "Checking frame ${done + 1} / $total"
            },
            style =
                MaterialTheme.typography.bodyMedium,
            color = TextSecondary,
            modifier =
                Modifier.padding(top = 6.dp)
        )

        if (state.probingCurrentName.isNotBlank()) {
            Text(
                state.probingCurrentName,
                style =
                    MaterialTheme.typography.bodySmall,
                color = TextSecondary,
                modifier =
                    Modifier.padding(top = 2.dp)
            )
        }
    }
}

@Composable
private fun FootageSummary(
    state: NewProjectUiState
) {
    val footage = state.footage

    Column(
        modifier =
            Modifier.padding(top = 16.dp),
        verticalArrangement =
            Arrangement.spacedBy(6.dp)
    ) {

        Text(
            if (state.isVideoSource) "Video detected" else "Sequence detected",
            style =
                MaterialTheme.typography.titleSmall,
            color = TextPrimary
        )

        LabeledValueRow(
            "Pattern",
            footage.detectedPattern
        )

        LabeledValueRow(
            "Frames",
            footage.frameCount.toString()
        )

        LabeledValueRow(
            "Resolution",
            "${footage.width} × ${footage.height}"
        )

        LabeledValueRow(
            "Total Size",
            FileUtils.humanReadableBytes(
                footage.totalSizeBytes
            )
        )

        if (state.isVideoSource) {
            state.videoInfo?.let { info ->
                LabeledValueRow("Frame Rate", "%.2f fps".format(info.frameRate))
                LabeledValueRow("Duration", formatVideoDuration(info.durationUs))
                info.mimeType?.let { LabeledValueRow("Video Codec", it.removePrefix("video/").uppercase()) }
                if (info.colorHdr) {
                    Text(
                        "HDR source detected. Display and tracking use the device video decoder.",
                        color = AccentWarning,
                        style = MaterialTheme.typography.bodySmall,
                        modifier = Modifier.padding(top = 4.dp)
                    )
                }
            }
        }

        if (!footage.isResolutionConsistent) {
            Text(
                "Warning: not all frames share the same resolution.",
                color = AccentWarning,
                style =
                    MaterialTheme.typography.bodyMedium,
                modifier =
                    Modifier.padding(top = 6.dp)
            )
        }

        if (!state.isVideoSource && footage.requiresProxyByDefault) {
            Text(
                "High-resolution footage detected — "
                        + "proxies are recommended. "
                        + "See the Proxy tab.",
                color = TextSecondary,
                style =
                    MaterialTheme.typography.bodyMedium,
                modifier =
                    Modifier.padding(top = 6.dp)
            )
        }
    }
}
private fun formatVideoDuration(durationUs: Long): String {
    val totalSeconds = (durationUs.coerceAtLeast(0L) / 1_000_000L)
    val hours = totalSeconds / 3600L
    val minutes = (totalSeconds % 3600L) / 60L
    val seconds = totalSeconds % 60L
    return if (hours > 0L) "%d:%02d:%02d".format(hours, minutes, seconds)
    else "%d:%02d".format(minutes, seconds)
}
