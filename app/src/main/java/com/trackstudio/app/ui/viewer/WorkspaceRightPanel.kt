package com.trackstudio.app.ui.viewer

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Pause
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material.icons.outlined.Build
import androidx.compose.material.icons.outlined.DeleteOutline
import androidx.compose.material.icons.outlined.Edit
import androidx.compose.material.icons.outlined.FolderOpen
import androidx.compose.material.icons.outlined.GpsFixed
import androidx.compose.material.icons.outlined.KeyboardArrowDown
import androidx.compose.material.icons.outlined.KeyboardArrowUp
import androidx.compose.material.icons.outlined.Refresh
import androidx.compose.material.icons.outlined.Schedule
import androidx.compose.material.icons.outlined.ScatterPlot
import androidx.compose.material.icons.outlined.ViewInAr
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.Icon
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.trackstudio.app.ui.theme.AccentError
import com.trackstudio.app.ui.theme.AccentPrimary
import com.trackstudio.app.ui.theme.AccentSuccess
import com.trackstudio.app.ui.theme.PanelBorder
import com.trackstudio.app.ui.theme.PanelSurfaceRaised
import com.trackstudio.app.ui.theme.TextPrimary
import com.trackstudio.app.ui.theme.TextSecondary
import com.trackstudio.app.tracking.CameraTrackingProgress
import com.trackstudio.app.viewmodel.CameraTrackingSummary
import com.trackstudio.app.viewmodel.EditorKeyframe
import java.util.Locale
import kotlin.math.roundToInt

/**
 * Right-hand tool panel for tracking, reconstruction output, and workspace tools.
 */
@Composable
fun WorkspaceRightPanel(
    projectName: String,
    fps: Double,
    frameCount: Int,
    isAutoTracking: Boolean,
    isTrackingBusy: Boolean,
    isTrackingPaused: Boolean,
    trackingProgress: CameraTrackingProgress?,
    trackingError: String?,
    trackingSummary: CameraTrackingSummary?,
    hasCameraSolve: Boolean,
    trackingExportMessage: String?,
    onExportCameraSolve: () -> Unit,
    onAutoTrack: () -> Unit,
    onCancelAutoTrack: () -> Unit,
    onToggleTrackingPause: () -> Unit,
    onOpen3DTest: () -> Unit,
    onOpenTrackerTools: () -> Unit,
    onOpenToolSettings: (String) -> Unit,
    onOpenReconstruction: () -> Unit,
    isReconstructionOpen: Boolean = false,
    selectedTrackingMode: String,
    onTrackingModeSelected: (String) -> Unit,
    motionPointCount: Int,
    currentFrame: Int,
    motionTrackEndFrame: Int,
    onMotionTrackEndFrameChanged: (Int) -> Unit,
    useColmapRecovery: Boolean,
    onColmapRecoveryChanged: (Boolean) -> Unit,
    onClearMotionPoints: () -> Unit,
    pointInteractionMode: String = "SELECT",
    onPointInteractionModeChanged: (String) -> Unit = {},
    selectedMotionPointId: String? = null,
    onDeleteSelectedMotionPoint: () -> Unit = {},
    motionSearchRadiusPx: Float = 36f,
    onMotionSearchRadiusChanged: (Float) -> Unit = {},
    selectedPlanarPointKind: String = "manual",
    planarManualSearchRadiusPx: Float = 36f,
    onPlanarManualSearchRadiusChanged: (Float) -> Unit = {},
    selectedPlanarManualPointIndex: Int = -1,
    onDeleteSelectedPlanarPoint: () -> Unit = {},
    cleanupAvailable: Boolean = false,
    cleanupBrushMode: String = "OFF",
    cleanupBrushColorArgb: Int = 0xFFFF5252.toInt(),
    cleanupBrushColors: List<Int> = emptyList(),
    cleanupBrushRadiusPx: Float = 18f,
    onCleanupBrushModeChanged: (String) -> Unit = {},
    onCleanupBrushColorChanged: (Int) -> Unit = {},
    onCleanupBrushRadiusChanged: (Float) -> Unit = {},
    onResetCleanupCloneSource: () -> Unit = {},
    planarSelectionTool: String,
    onPlanarSelectionToolChanged: (String) -> Unit,
    planarFeatureMode: String,
    onPlanarFeatureModeChanged: (String) -> Unit,
    planarPointCount: Int,
    onPlanarFinishPolygon: () -> Unit,
    onPlanarClearSurface: () -> Unit,
    manualTrackingActive: Boolean = false,
    keyframeCount: Int = 0,
    keyframes: List<EditorKeyframe> = emptyList(),
    onDeleteKeyframe: (String) -> Unit = {},
    onToggleKeyframeLock: (EditorKeyframe) -> Unit = {},
    onAddKeyframe: () -> Unit = {},
    onManualTrackingSelected: () -> Unit = {},
    onExitManualTracking: () -> Unit = {},
    modifier: Modifier = Modifier
) {
    var selectedTab by remember { mutableStateOf("Tracking") }
    var brushSettingsOpen by remember { mutableStateOf(false) }

    if (manualTrackingActive) {
        Column(
            modifier = modifier.fillMaxWidth().verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            PanelCard(modifier = Modifier.fillMaxWidth()) {
                Column(Modifier.fillMaxWidth().padding(14.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                        Text("MANUAL TRACKING", color = AccentPrimary, fontSize = 12.sp, fontWeight = FontWeight.SemiBold,
                            modifier = Modifier.weight(1f))
                        Text("EXIT ✕", color = TextSecondary, fontSize = 11.sp,
                            modifier = Modifier.clickable(onClick = onExitManualTracking).padding(6.dp))
                    }
                    Text(
                        "Scrub to a frame, select or place a tracking point in the viewer, then save its position as a keyframe. Planar surface keyframes can also be saved from the current tracked points.",
                        color = TextSecondary, fontSize = 11.sp
                    )
                    Text("TRACKING TYPE", color = TextSecondary, fontSize = 10.sp, fontWeight = FontWeight.SemiBold)
                    TrackingOptionSelector(
                        selected = selectedTrackingMode,
                        options = listOf("Motion Tracking", "Planar Tracker"),
                        onSelected = onTrackingModeSelected,
                        enabled = !isTrackingBusy
                    )
                    Text("FRAME $currentFrame", color = TextSecondary, fontSize = 11.sp)
                    Text("KEYFRAMES · $keyframeCount", color = TextPrimary, fontSize = 13.sp, fontWeight = FontWeight.Medium)
                    val orderedKeyframes = keyframes.sortedWith(compareBy<EditorKeyframe> { it.frameIndex }.thenBy { it.targetType }.thenBy { it.targetId })
                    if (orderedKeyframes.isNotEmpty()) {
                        val visibleKeyframes = orderedKeyframes.sortedBy { kotlin.math.abs(it.frameIndex - currentFrame) }.take(30).sortedWith(compareBy<EditorKeyframe> { it.frameIndex }.thenBy { it.targetType })
                        Text("NEAREST KEYFRAMES · ${visibleKeyframes.size} OF ${orderedKeyframes.size}", color = TextSecondary, fontSize = 9.sp)
                        Column(verticalArrangement = Arrangement.spacedBy(5.dp)) {
                            visibleKeyframes.forEach { keyframe ->
                                Row(
                                    Modifier.fillMaxWidth().clip(RoundedCornerShape(7.dp))
                                        .background(if (keyframe.frameIndex == currentFrame) Color(0x2236D9B5) else PanelSurfaceRaised)
                                        .padding(horizontal = 8.dp, vertical = 7.dp),
                                    verticalAlignment = Alignment.CenterVertically
                                ) {
                                    Column(
                                        Modifier.weight(1f),
                                        verticalArrangement = Arrangement.spacedBy(2.dp)
                                    ) {
                                        Text("FRAME ${keyframe.frameIndex + 1}", color = TextPrimary, fontSize = 11.sp, fontWeight = FontWeight.SemiBold)
                                        Text("${keyframe.targetType.replace('_', ' ')} · ${keyframe.source}", color = TextSecondary, fontSize = 9.sp)
                                    }
                                    Text(
                                        if (keyframe.locked) "UNLOCK" else "LOCK",
                                        color = AccentPrimary, fontSize = 9.sp,
                                        modifier = Modifier.clickable { onToggleKeyframeLock(keyframe) }.padding(horizontal = 5.dp, vertical = 7.dp)
                                    )
                                    Text(
                                        "✕", color = AccentError, fontSize = 12.sp,
                                        modifier = Modifier.clickable { onDeleteKeyframe(keyframe.id) }.padding(start = 5.dp, end = 2.dp, top = 5.dp, bottom = 5.dp)
                                    )
                                }
                            }
                        }
                    } else {
                        Text("No keyframes yet. Add one at the current frame to start a manual or hybrid track.", color = TextSecondary, fontSize = 10.sp)
                    }
                    Text(
                        "＋  ADD KEYFRAME", color = AccentPrimary, fontSize = 12.sp, fontWeight = FontWeight.SemiBold,
                        modifier = Modifier.fillMaxWidth().clip(RoundedCornerShape(7.dp))
                            .background(Color(0x2236D9B5)).clickable(onClick = onAddKeyframe)
                            .padding(horizontal = 12.dp, vertical = 12.dp)
                    )
                }
            }
        }
    } else {
    Column(
        modifier = modifier.verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        if (brushSettingsOpen) {
            PanelCard(modifier = Modifier.fillMaxWidth()) {
                Column(Modifier.fillMaxWidth().padding(14.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                        Text("BRUSH SETTINGS", color = AccentPrimary, fontSize = 13.sp, fontWeight = FontWeight.SemiBold, modifier = Modifier.weight(1f))
                        Text("BACK", color = TextSecondary, fontSize = 11.sp, modifier = Modifier.clickable { brushSettingsOpen = false }.padding(6.dp))
                    }
                    Text(if (cleanupAvailable) "Select a colour and paint. Strokes follow the active tracker across frames." else "Select a colour and paint on this frame. Complete Motion or Planar tracking to make strokes follow the surface across frames.", color = TextSecondary, fontSize = 11.sp)
                    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        BrushModeButton("SELECT", cleanupBrushMode == "SELECT", true) {
                            onCleanupBrushModeChanged(if (cleanupBrushMode == "SELECT") "OFF" else "SELECT")
                        }
                        BrushModeButton("PAINT", cleanupBrushMode == "PAINT", true) {
                            onCleanupBrushModeChanged(if (cleanupBrushMode == "PAINT") "OFF" else "PAINT")
                        }
                    }
                    Text("SELECTED COLOURS · ${cleanupBrushColors.size}", color = TextSecondary, fontSize = 10.sp, fontWeight = FontWeight.SemiBold)
                    Row(
                        Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(7.dp)
                    ) {
                        cleanupBrushColors.forEach { argb ->
                            Box(Modifier.size(30.dp).clip(CircleShape).background(Color(argb))
                                .border(2.dp, if (argb == cleanupBrushColorArgb) AccentPrimary else PanelBorder, CircleShape)
                                .clickable { onCleanupBrushColorChanged(argb) })
                        }
                    }
                    Text("Active colour", color = TextSecondary, fontSize = 10.sp)
                    MarkerColourSelector(cleanupBrushColorArgb, onCleanupBrushColorChanged)
                    Text("Brush size · ${cleanupBrushRadiusPx.toInt()} px", color = TextPrimary, fontSize = 11.sp)
                    Slider(value = cleanupBrushRadiusPx.coerceIn(4f, 90f), onValueChange = onCleanupBrushRadiusChanged, valueRange = 4f..90f, enabled = true)
                    Text("STOP BRUSH", color = AccentError, fontSize = 12.sp, fontWeight = FontWeight.SemiBold,
                        modifier = Modifier.fillMaxWidth().clip(RoundedCornerShape(8.dp)).background(PanelSurfaceRaised)
                            .clickable { onCleanupBrushModeChanged("OFF") }.padding(12.dp))
                }
            }
        } else {
        PanelCard(modifier = Modifier.fillMaxWidth()) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(62.dp)
                    .padding(horizontal = 6.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                InspectorTab(
                    title = "Tracking",
                    icon = Icons.Outlined.GpsFixed,
                    selected = selectedTab == "Tracking",
                    onClick = { selectedTab = "Tracking" },
                    modifier = Modifier.weight(1f)
                )
                InspectorTab(
                    title = "Tools",
                    icon = Icons.Outlined.Build,
                    selected = selectedTab == "Tools",
                    onClick = { selectedTab = "Tools" },
                    modifier = Modifier.weight(1f)
                )
                InspectorTab(
                    title = "Project",
                    icon = Icons.Outlined.FolderOpen,
                    selected = selectedTab == "Project",
                    onClick = { selectedTab = "Project" },
                    modifier = Modifier.weight(1f)
                )
            }
        }

        when (selectedTab) {
            "Tracking" -> TrackingToolsCard(
                isAutoTracking, isTrackingBusy, isTrackingPaused, trackingProgress, trackingError, trackingSummary,
                hasCameraSolve, trackingExportMessage, onExportCameraSolve, onAutoTrack, onCancelAutoTrack,
                onToggleTrackingPause, selectedTrackingMode, onTrackingModeSelected,
                isReconstructionOpen, onOpenReconstruction,
                if (planarSelectionTool == "Manual Points") planarPointCount >= 4 else planarPointCount >= 3,
                planarSelectionTool,
                pointInteractionMode, onPointInteractionModeChanged,
                selectedMotionPointId, onDeleteSelectedMotionPoint,
                selectedPlanarManualPointIndex, onDeleteSelectedPlanarPoint,
                selectedPlanarPointKind, motionSearchRadiusPx, onMotionSearchRadiusChanged,
                planarManualSearchRadiusPx, onPlanarManualSearchRadiusChanged
            )
            "Tools" -> QuickActionsCard(
                onOpen3DTest = onOpen3DTest,
                onOpenTrackerTools = onOpenTrackerTools,
                onOpenToolSettings = onOpenToolSettings,
                onOpenReconstruction = onOpenReconstruction,
                selectedTrackingMode = selectedTrackingMode,
                onTrackingModeSelected = onTrackingModeSelected,
                isAutoTracking = isTrackingBusy,
                planarSelectionTool = planarSelectionTool,
                onPlanarSelectionToolChanged = onPlanarSelectionToolChanged,
                onPlanarFinishPolygon = onPlanarFinishPolygon,
                onPlanarClearSurface = onPlanarClearSurface,
                onClearMotionPoints = onClearMotionPoints,
                selectedPlanarManualPointIndex = selectedPlanarManualPointIndex,
                onDeleteSelectedPlanarPoint = onDeleteSelectedPlanarPoint,
                onOpenBrushSettings = { brushSettingsOpen = true },
                cleanupAvailable = cleanupAvailable,
                cleanupBrushMode = cleanupBrushMode,
                cleanupBrushColorArgb = cleanupBrushColorArgb,
                cleanupBrushRadiusPx = cleanupBrushRadiusPx,
                onCleanupBrushModeChanged = onCleanupBrushModeChanged,
                onCleanupBrushColorChanged = onCleanupBrushColorChanged,
                onCleanupBrushRadiusChanged = onCleanupBrushRadiusChanged,
                onResetCleanupCloneSource = onResetCleanupCloneSource,
                manualTrackingActive = manualTrackingActive,
                keyframeCount = keyframeCount,
                onAddKeyframe = onAddKeyframe,
                onManualTrackingSelected = onManualTrackingSelected
            )
            else -> ProjectSummaryCard(projectName, fps, frameCount)
        }
        }
    }
    }
}

@Composable
private fun InspectorTab(
    title: String,
    icon: ImageVector,
    selected: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    Column(
        modifier = modifier
            .fillMaxWidth()
            .height(62.dp)
            .clickable(onClick = onClick),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.Center
    ) {
        Icon(
            imageVector = icon,
            contentDescription = title,
            tint = if (selected) AccentPrimary else TextSecondary,
            modifier = Modifier.size(21.dp)
        )
        Text(
            text = title,
            color = if (selected) AccentPrimary else TextSecondary,
            fontSize = 12.sp,
            fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Normal,
            modifier = Modifier.padding(top = 4.dp)
        )
        if (selected) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(2.dp)
                    .background(AccentPrimary)
            )
        } else {
            Spacer(Modifier.height(2.dp))
        }
    }
}

@Composable
private fun ProjectSummaryCard(
    projectName: String,
    fps: Double,
    frameCount: Int
) {
    PanelCard(modifier = Modifier.fillMaxWidth()) {
        CollapsibleSection(
            icon = Icons.Outlined.ViewInAr,
            title = "Project Details",
            titleSize = 16
        ) {
            ProjectDetailRow("Name", projectName.ifBlank { "Untitled Project" })
            ProjectDetailRow("Frame rate", "${fps.toInt()} FPS")
            ProjectDetailRow("Footage", "$frameCount frames")
        }
    }
}

@Composable
private fun ProjectDetailRow(label: String, value: String) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 14.dp, vertical = 6.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(
            text = label,
            color = TextSecondary,
            fontSize = 12.sp,
            modifier = Modifier.weight(1f)
        )
        Text(
            text = value,
            color = TextPrimary,
            fontSize = 12.sp,
            maxLines = 1
        )
    }
}

@Composable
private fun TrackingToolsCard(
    isAutoTracking: Boolean,
    isTrackingBusy: Boolean,
    isTrackingPaused: Boolean,
    progress: CameraTrackingProgress?,
    error: String?,
    summary: CameraTrackingSummary?,
    hasCameraSolve: Boolean,
    trackingExportMessage: String?,
    onExportCameraSolve: () -> Unit,
    onAutoTrack: () -> Unit,
    onCancelAutoTrack: () -> Unit,
    onToggleTrackingPause: () -> Unit,
    selectedTrackingMode: String,
    onTrackingModeSelected: (String) -> Unit,
    isReconstructionOpen: Boolean,
    onOpenReconstruction: () -> Unit,
    planarSurfaceReady: Boolean,
    planarSelectionTool: String,
    pointInteractionMode: String,
    onPointInteractionModeChanged: (String) -> Unit,
    selectedMotionPointId: String?,
    onDeleteSelectedMotionPoint: () -> Unit,
    selectedPlanarPointIndex: Int,
    onDeleteSelectedPlanarPoint: () -> Unit,
    selectedPlanarPointKind: String,
    motionSearchRadiusPx: Float,
    onMotionSearchRadiusChanged: (Float) -> Unit,
    planarManualSearchRadiusPx: Float,
    onPlanarManualSearchRadiusChanged: (Float) -> Unit
) {
    var detailsExpanded by remember { mutableStateOf(false) }
    PanelCard(modifier = Modifier.fillMaxWidth()) {
        Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            TrackingOptionSelector(
                selected = selectedTrackingMode,
                options = listOf("3D Cam Track", "Motion Tracking", "Planar Tracker"),
                onSelected = onTrackingModeSelected,
                enabled = !isTrackingBusy
            )
            Box(
                modifier = Modifier.fillMaxWidth().height(48.dp).clip(RoundedCornerShape(8.dp))
                    .background(if (isAutoTracking) PanelSurfaceRaised else AccentPrimary)
                    .clickable(enabled = !isTrackingBusy && (selectedTrackingMode != "Planar Tracker" || planarSurfaceReady), onClick = onAutoTrack)
                    .padding(horizontal = 12.dp),
                contentAlignment = Alignment.Center
            ) {
                Column(Modifier.fillMaxWidth(), horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.Center) {
                    Text(
                        when {
                            isAutoTracking -> "Tracking · ${progress?.frameLabel ?: "Processing"}"
                            selectedTrackingMode == "Planar Tracker" -> if (planarSurfaceReady) "Start Planar Track" else "Complete planar selection first"
                            else -> "Auto Track"
                        },
                        color = if (isAutoTracking) TextPrimary else Color.White,
                        fontSize = 12.sp, fontWeight = FontWeight.SemiBold, maxLines = 1
                    )
                    if (isAutoTracking) {
                        Box(Modifier.fillMaxWidth().padding(top = 5.dp).height(3.dp).clip(RoundedCornerShape(2.dp)).background(PanelBorder)) {
                            Box(Modifier.fillMaxWidth((progress?.fraction ?: 0f).coerceIn(0f, 1f)).height(3.dp).background(AccentPrimary))
                        }
                        Row(Modifier.fillMaxWidth().padding(top = 3.dp), verticalAlignment = Alignment.CenterVertically) {
                            Text(progress?.phase ?: "Preparing", color = TextSecondary, fontSize = 9.sp, maxLines = 1, modifier = Modifier.weight(1f))
                            Text(((progress?.fraction ?: 0f) * 100).roundToInt().toString() + "%", color = TextSecondary, fontSize = 9.sp)
                        }
                    }
                }
            }
            if (selectedTrackingMode == "3D Cam Track") {
                ChromeButton(
                    text = if (isReconstructionOpen) "Hide 3D Reconstruction" else "Open 3D Reconstruction",
                    icon = Icons.Outlined.ScatterPlot,
                    onClick = onOpenReconstruction,
                    modifier = Modifier.fillMaxWidth(),
                    height = 40.dp,
                    enabled = hasCameraSolve
                )
            }
            if (selectedTrackingMode == "Motion Tracking" || selectedTrackingMode == "Planar Tracker") {
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    PointModeButton("Add Point", pointInteractionMode == "ADD", !isTrackingBusy) {
                        onPointInteractionModeChanged("ADD")
                    }
                    PointModeButton("Select Point", pointInteractionMode == "SELECT", !isTrackingBusy) {
                        onPointInteractionModeChanged("SELECT")
                    }
                }
                val hasSelectedPoint = if (selectedTrackingMode == "Motion Tracking") selectedMotionPointId != null else selectedPlanarPointIndex >= 0
                if (hasSelectedPoint) {
                    ChromeButton(
                        text = "Delete Selected Point",
                        icon = Icons.Outlined.DeleteOutline,
                        onClick = if (selectedTrackingMode == "Motion Tracking") onDeleteSelectedMotionPoint else onDeleteSelectedPlanarPoint,
                        modifier = Modifier.fillMaxWidth(),
                        height = 38.dp,
                        enabled = !isTrackingBusy
                    )
                }
                if (selectedTrackingMode == "Motion Tracking") {
                    Text("Search size · ${motionSearchRadiusPx.toInt()} px", color = TextPrimary, fontSize = 11.sp)
                    Slider(value = motionSearchRadiusPx.coerceIn(12f, 240f), onValueChange = onMotionSearchRadiusChanged, valueRange = 12f..240f)
                } else if (planarSelectionTool == "Manual Points") {
                    Text("Circle search size · ${planarManualSearchRadiusPx.toInt()} px", color = TextPrimary, fontSize = 11.sp)
                    Slider(value = planarManualSearchRadiusPx.coerceIn(12f, 240f), onValueChange = onPlanarManualSearchRadiusChanged, valueRange = 12f..240f)
                }
            }
            if (isAutoTracking) {
                if (selectedTrackingMode == "3D Cam Track") {
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    ChromeButton(
                        text = "Pause",
                        icon = Icons.Filled.Pause,
                        onClick = { if (!isTrackingPaused) onToggleTrackingPause() },
                        modifier = Modifier.weight(1f),
                        height = 40.dp,
                        enabled = !isTrackingPaused
                    )
                    ChromeButton(
                        text = "Resume",
                        icon = Icons.Filled.PlayArrow,
                        onClick = { if (isTrackingPaused) onToggleTrackingPause() },
                        modifier = Modifier.weight(1f),
                        height = 40.dp,
                        enabled = isTrackingPaused
                    )
                }
                }
                ChromeButton(text = "Cancel Tracking", icon = Icons.Filled.Stop, onClick = onCancelAutoTrack, modifier = Modifier.fillMaxWidth(), height = 40.dp)
                if (isTrackingPaused) {
                    Text("Paused at a solver checkpoint. Keep the app open; progress remains in memory.", color = TextSecondary, fontSize = 10.sp)
                }
            }
            if (error != null) Text(error, color = AccentError, fontSize = 11.sp)
            if (summary != null && selectedTrackingMode == "3D Cam Track") {
                Text("${summary.registeredCameras}/${summary.totalFrames} cameras registered · ${summary.landmarkCount} 3D points", color = TextPrimary, fontSize = 11.sp)
                Text("Inlier ratio ${(summary.inlierRatio * 100).roundToInt()}% · estimated intrinsics", color = TextSecondary, fontSize = 10.sp)
                Text(
                    "Mean solve error ${String.format(Locale.US, "%.2f", summary.meanReprojectionErrorPx)} px",
                    color = if (summary.meanReprojectionErrorPx <= 2.0) AccentSuccess else AccentError,
                    fontSize = 11.sp
                )
                if (hasCameraSolve) {
                    ChromeButton(
                        text = "Export Camera Solve",
                        onClick = onExportCameraSolve,
                        modifier = Modifier.fillMaxWidth(),
                        enabled = !isTrackingBusy
                    )
                    trackingExportMessage?.let { message ->
                        Text(
                            message,
                            color = if (message.startsWith("Camera solve exported")) AccentSuccess else TextSecondary,
                            fontSize = 10.sp
                        )
                    }
                }
            }
        }
        if (selectedTrackingMode == "3D Cam Track") {
        SectionDivider()
        Row(Modifier.fillMaxWidth().clickable { detailsExpanded = !detailsExpanded }.padding(horizontal = 14.dp, vertical = 13.dp), verticalAlignment = Alignment.CenterVertically) {
            Icon(Icons.Outlined.ScatterPlot, null, tint = AccentPrimary, modifier = Modifier.size(19.dp))
            Text("Solve Details", color = TextPrimary, fontSize = 14.sp, modifier = Modifier.weight(1f).padding(start = 10.dp))
            Icon(if (detailsExpanded) Icons.Outlined.KeyboardArrowUp else Icons.Outlined.KeyboardArrowDown, null, tint = TextSecondary)
        }
        if (detailsExpanded) {
            ProjectDetailRow("Registered cameras", summary?.registeredCameras?.toString() ?: "—")
            ProjectDetailRow("3D landmarks", summary?.landmarkCount?.toString() ?: "—")
            ProjectDetailRow(
                "Mean reprojection error",
                summary?.let { "${String.format(Locale.US, "%.2f", it.meanReprojectionErrorPx)} px" } ?: "—"
            )
            ProjectDetailRow("Initial pair", summary?.initialPairFrames?.let { "${it.first + 1} – ${it.second + 1}" } ?: "—")
            ProjectDetailRow(
                "View graph edges",
                summary?.let { "${it.viewGraphAcceptedEdgeCount} / ${it.viewGraphEdgeCount} accepted" } ?: "—"
            )
            ProjectDetailRow("Global rotation iterations", summary?.globalRotationIterations?.toString() ?: "—")
            ProjectDetailRow(
                "Global positioning",
                summary?.let {
                    if (it.globalPositioningApplied) "Applied · ${it.globalPositioningIterations} iterations"
                    else it.globalPositioningStatus
                } ?: "—"
            )
            ProjectDetailRow(
                "Ceres cost",
                summary?.takeIf {
                    it.globalPositioningInitialCost.isFinite() &&
                        it.globalPositioningFinalCost.isFinite()
                }?.let {
                    "${String.format(Locale.US, "%.3g", it.globalPositioningInitialCost)} → ${String.format(Locale.US, "%.3g", it.globalPositioningFinalCost)}"
                } ?: "—"
            )
        }
        }
    }
}

@Composable
private fun RowScope.PointModeButton(label: String, selected: Boolean, enabled: Boolean, onClick: () -> Unit) {
    Box(
        Modifier.weight(1f).height(40.dp).clip(RoundedCornerShape(8.dp))
            .background(if (selected) AccentPrimary.copy(alpha = 0.22f) else PanelSurfaceRaised)
            .border(1.dp, if (selected) AccentPrimary else PanelBorder, RoundedCornerShape(8.dp))
            .clickable(enabled = enabled, onClick = onClick),
        contentAlignment = Alignment.Center
    ) {
        Text(if (selected) "✓ $label" else label, color = if (selected) AccentPrimary else TextPrimary,
            fontSize = 11.sp, fontWeight = FontWeight.SemiBold)
    }
}

@Composable
private fun TrackingOptionSelector(
    selected: String,
    options: List<String>,
    onSelected: (String) -> Unit,
    enabled: Boolean = true
) {
    Row(
        modifier = Modifier.fillMaxWidth().padding(horizontal = 10.dp),
        horizontalArrangement = Arrangement.spacedBy(6.dp)
    ) {
        options.forEach { option ->
            val label = when (option) {
                "3D Cam Track" -> "3D Cam"
                "Motion Tracking" -> "Motion"
                "Planar Tracker" -> "Planar"
                else -> option
            }
            val isSelected = selected == option
            Box(
                modifier = Modifier.weight(1f)
                    .clip(RoundedCornerShape(8.dp))
                    .background(if (isSelected) AccentPrimary.copy(alpha = 0.22f) else PanelSurfaceRaised)
                    .border(1.dp, if (isSelected) AccentPrimary else PanelBorder, RoundedCornerShape(8.dp))
                    .clickable(enabled = enabled) { onSelected(option) }
                    .padding(horizontal = 4.dp, vertical = 12.dp),
                contentAlignment = Alignment.Center
            ) {
                Text(
                    text = label,
                    color = if (isSelected) AccentPrimary else TextPrimary,
                    fontSize = 11.sp,
                    fontWeight = if (isSelected) FontWeight.SemiBold else FontWeight.Medium,
                    maxLines = 1
                )
            }
        }
    }
}

@Composable
private fun TrackSettingsSection() {
    var pointSize by remember { mutableFloatStateOf(0.27f) }
    var sensitivity by remember { mutableFloatStateOf(0.7f) }
    var continuous by remember { mutableStateOf(true) }

    CollapsibleSection(title = "Track Settings") {
        LabeledSlider(
            label = "Point Size",
            valueText = "${(1 + pointSize * 11).roundToInt()} px",
            value = pointSize,
            onValueChange = { pointSize = it }
        )

        LabeledSlider(
            label = "Detection Sensitivity",
            valueText = "${(sensitivity * 100).roundToInt()}%",
            value = sensitivity,
            onValueChange = { sensitivity = it }
        )

        ToggleRow(
            label = "Track Continuously",
            checked = continuous,
            onCheckedChange = { continuous = it }
        )
    }
}

@Composable
private fun ReconstructionSection() {
    var showGrid by remember { mutableStateOf(true) }
    var showFrustum by remember { mutableStateOf(false) }
    var scale by remember { mutableFloatStateOf(0.47f) }

    CollapsibleSection(
        icon = Icons.Outlined.ViewInAr,
        title = "3D Reconstruction"
    ) {
        ToggleRow(
            label = "Show 3D Grid",
            checked = showGrid,
            onCheckedChange = { showGrid = it }
        )

        ToggleRow(
            label = "Show Camera Frustum",
            checked = showFrustum,
            onCheckedChange = { showFrustum = it }
        )

        LabeledSlider(
            label = "Scene Scale",
            valueText = String.format(Locale.US, "%.1f", 0.1f + scale * 1.9f),
            value = scale,
            onValueChange = { scale = it }
        )
    }
}

@Composable
private fun TrackPointsSection() {
    CollapsibleSection(
        icon = Icons.Outlined.ScatterPlot,
        title = "Track Points"
    ) {
        // Counts stay at zero until real tracking exists.
        PointCountRow("Active Points", 0, AccentSuccess)
        PointCountRow("Lost Points", 0, AccentError)
        PointCountRow("Total Points", 0, AccentPrimary)
    }
}

@Composable
private fun QuickActionsCard(
    onOpen3DTest: () -> Unit,
    onOpenTrackerTools: () -> Unit,
    onOpenToolSettings: (String) -> Unit,
    onOpenReconstruction: () -> Unit,
    onOpenBrushSettings: () -> Unit,
    selectedTrackingMode: String,
    onTrackingModeSelected: (String) -> Unit,
    isAutoTracking: Boolean,
    planarSelectionTool: String,
    onPlanarSelectionToolChanged: (String) -> Unit,
    onPlanarFinishPolygon: () -> Unit,
    onPlanarClearSurface: () -> Unit,
    onClearMotionPoints: () -> Unit,
    selectedPlanarManualPointIndex: Int,
    onDeleteSelectedPlanarPoint: () -> Unit,
    cleanupAvailable: Boolean,
    cleanupBrushMode: String,
    cleanupBrushColorArgb: Int,
    cleanupBrushRadiusPx: Float,
    onCleanupBrushModeChanged: (String) -> Unit,
    onCleanupBrushColorChanged: (Int) -> Unit,
    onCleanupBrushRadiusChanged: (Float) -> Unit,
    onResetCleanupCloneSource: () -> Unit,
    manualTrackingActive: Boolean,
    keyframeCount: Int,
    onAddKeyframe: () -> Unit,
    onManualTrackingSelected: () -> Unit
) {
    PanelCard(modifier = Modifier.fillMaxWidth()) {
        Column(Modifier.padding(10.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            ToolEntry(
                "Manual Tracking",
                "Place and edit keyframes by scrubbing through the footage.",
                Icons.Outlined.GpsFixed,
                onManualTrackingSelected
            )
            ToolEntry(
                "Test Object",
                "Adjust the test object and TrackStudio logo controls used by Motion and Planar tracking.",
                Icons.Outlined.ViewInAr
            ) { onOpen3DTest() }
            ToolEntry(
                "Motion Tracker",
                "Point and Circle Search, engine selection and motion controls.",
                Icons.Outlined.GpsFixed
            ) { onOpenToolSettings("Motion Tracker") }
            ToolEntry(
                "Planar Tracker",
                "Rectangle, Polygon and Circle Search, engine selection and surface controls.",
                Icons.Outlined.ViewInAr
            ) { onOpenToolSettings("Planar Tracker") }
            ToolEntry(
                "3D Camera Tracker",
                "Camera solve and 3D reconstruction tracking controls.",
                Icons.Outlined.GpsFixed
            ) { onOpenToolSettings("3D Cam Tracker") }
            ToolEntry(
                "3D Reconstruction",
                "Open the solved camera path and sparse 3D scene.",
                Icons.Outlined.ScatterPlot
            ) { onOpenReconstruction() }
            ToolEntry(
                "Tracker Settings",
                "Shared colour, size, outline, opacity and track-point appearance.",
                Icons.Outlined.Build,
                onOpenTrackerTools
            )
            if (selectedTrackingMode == "Motion Tracking" || selectedTrackingMode == "Planar Tracker") {
                SectionDivider()
                ToolEntry(
                    "Brush",
                    "Select colours and paint tracked footage.",
                    Icons.Outlined.Edit
                ) { onOpenBrushSettings() }
            }
        }
    }
}

@Composable
private fun RowScope.BrushModeButton(label: String, selected: Boolean, enabled: Boolean, onClick: () -> Unit) {
    Text(
        label,
        color = if (selected) AccentPrimary else if (enabled) TextPrimary else TextSecondary,
        fontSize = 12.sp,
        fontWeight = FontWeight.SemiBold,
        textAlign = androidx.compose.ui.text.style.TextAlign.Center,
        modifier = Modifier.weight(1f).clip(RoundedCornerShape(8.dp))
            .background(if (selected) Color(0x2236D9B5) else PanelSurfaceRaised)
            .clickable(enabled = enabled, onClick = onClick)
            .padding(vertical = 13.dp)
    )
}

@Composable
private fun ToolEntry(title: String, subtitle: String, icon: ImageVector, onClick: () -> Unit) {
    Row(
        modifier = Modifier.fillMaxWidth().clip(RoundedCornerShape(9.dp))
            .background(PanelSurfaceRaised).clickable(onClick = onClick).padding(12.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Icon(icon, contentDescription = null, tint = AccentPrimary, modifier = Modifier.size(22.dp))
        Text(
            title,
            color = TextPrimary,
            fontSize = 13.sp,
            fontWeight = FontWeight.SemiBold,
            modifier = Modifier.weight(1f).padding(start = 10.dp)
        )
        Icon(Icons.Outlined.KeyboardArrowDown, contentDescription = "Open $title", tint = TextSecondary)
    }
}

// ---------------------------------------------------------------------------
// Building blocks
// ---------------------------------------------------------------------------

@Composable
private fun CollapsibleSection(
    title: String,
    modifier: Modifier = Modifier,
    icon: ImageVector? = null,
    titleSize: Int = 14,
    initiallyExpanded: Boolean = true,
    content: @Composable ColumnScope.() -> Unit
) {
    var expanded by remember { mutableStateOf(initiallyExpanded) }

    Column(modifier = modifier.fillMaxWidth()) {

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .clickable { expanded = !expanded }
                .padding(horizontal = 14.dp, vertical = 12.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            if (icon != null) {
                Icon(
                    imageVector = icon,
                    contentDescription = null,
                    tint = AccentPrimary,
                    modifier = Modifier.size(20.dp)
                )

                Spacer(Modifier.size(10.dp))
            }

            Text(
                text = title,
                color = TextPrimary,
                fontSize = titleSize.sp,
                fontWeight = FontWeight.Medium,
                modifier = Modifier.weight(1f)
            )

            Icon(
                imageVector =
                    if (expanded) Icons.Outlined.KeyboardArrowUp
                    else Icons.Outlined.KeyboardArrowDown,
                contentDescription = null,
                tint = TextSecondary,
                modifier = Modifier.size(20.dp)
            )
        }

        if (expanded) {
            content()

            Spacer(Modifier.height(6.dp))
        }
    }
}

@Composable
private fun SectionDivider() {
    Box(
        modifier = Modifier
            .fillMaxWidth()
            .height(1.dp)
            .background(PanelBorder)
    )
}

@Composable
private fun LabeledSlider(
    label: String,
    valueText: String,
    value: Float,
    onValueChange: (Float) -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 14.dp, vertical = 2.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(
                text = label,
                color = TextPrimary,
                fontSize = 13.sp,
                modifier = Modifier.weight(1f)
            )

            Text(
                text = valueText,
                color = TextSecondary,
                fontSize = 12.sp
            )
        }

        ThinSlider(
            value = value,
            onValueChange = onValueChange,
            modifier = Modifier.fillMaxWidth()
        )
    }
}

@Composable
private fun ToggleRow(
    label: String,
    checked: Boolean,
    onCheckedChange: (Boolean) -> Unit
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 14.dp, vertical = 2.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(
            text = label,
            color = TextPrimary,
            fontSize = 13.sp,
            modifier = Modifier.weight(1f)
        )

        Switch(
            checked = checked,
            onCheckedChange = onCheckedChange,
            colors = SwitchDefaults.colors(
                checkedThumbColor = Color.White,
                checkedTrackColor = AccentPrimary,
                uncheckedThumbColor = TextSecondary,
                uncheckedTrackColor = PanelSurfaceRaised,
                uncheckedBorderColor = PanelBorder
            )
        )
    }
}

@Composable
private fun PointCountRow(
    label: String,
    count: Int,
    dotColor: Color
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 14.dp, vertical = 5.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Box(
            modifier = Modifier
                .size(10.dp)
                .clip(CircleShape)
                .background(dotColor)
        )

        Text(
            text = label,
            color = TextPrimary,
            fontSize = 13.sp,
            modifier = Modifier
                .padding(start = 10.dp)
                .weight(1f)
        )

        Text(
            text = count.toString(),
            color = TextSecondary,
            fontSize = 13.sp
        )
    }
}
