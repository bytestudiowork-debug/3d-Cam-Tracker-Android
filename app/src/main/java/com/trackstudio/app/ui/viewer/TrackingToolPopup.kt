package com.trackstudio.app.ui.viewer

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsDraggedAsState
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material3.Icon
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Popup
import androidx.compose.ui.window.PopupProperties
import androidx.compose.ui.unit.sp
import com.trackstudio.app.motion.model.MotionSearchMode
import com.trackstudio.app.tracking.ReconstructionMode
import com.trackstudio.app.ui.theme.AccentPrimary
import com.trackstudio.app.ui.theme.PanelBackground
import com.trackstudio.app.ui.theme.PanelBorder
import com.trackstudio.app.ui.theme.PanelSurfaceRaised
import com.trackstudio.app.ui.theme.TextPrimary
import com.trackstudio.app.ui.theme.TextSecondary
import kotlin.math.roundToInt
import kotlin.math.atan2
import android.graphics.Color as AndroidColor

@Composable
internal fun TrackingToolPopup(
    title: String,
    currentFrame: Int,
    frameCount: Int,
    trackPointCount: Int,
    anchorSegmentCount: Int,
    showAnchor: Boolean,
    showAnchorPin: Boolean,
    colmapRecoveryEnabled: Boolean,
    anchorX: Double,
    anchorY: Double,
    anchorZ: Double,
    defaultAnchorX: Double,
    defaultAnchorY: Double,
    defaultAnchorZ: Double,
    anchorAxisLength: Double,
    anchorLineWidthDp: Float,
    logoRotationX: Float,
    logoRotationY: Float,
    logoRotationZ: Float,
    onLogoRotationChanged: (Float, Float, Float) -> Unit,
    onAnchorChanged: (Boolean) -> Unit,
    onAnchorPinChanged: (Boolean) -> Unit,
    onColmapRecoveryChanged: (Boolean) -> Unit,
    motionSearchMode: MotionSearchMode,
    onMotionSearchModeChanged: (MotionSearchMode) -> Unit,
    motionSearchRadiusPx: Float,
    onMotionSearchRadiusChanged: (Float) -> Unit,
    motionTrackEndFrame: Int,
    onMotionTrackEndFrameChanged: (Int) -> Unit,
    reconstructionMode: ReconstructionMode,
    onReconstructionModeChanged: (ReconstructionMode) -> Unit,
    planarSelectionTool: String,
    onPlanarSelectionToolChanged: (String) -> Unit,
    planarFeatureMode: String,
    onPlanarFeatureModeChanged: (String) -> Unit,
    planarPointCount: Int,
    planarManualPointCount: Int,
    planarManualSearchRadiusPx: Float,
    onPlanarManualSearchRadiusChanged: (Float) -> Unit,
    onPlanarFinishPolygon: () -> Unit,
    onPlanarClearSurface: () -> Unit,
    onClearMotionPoints: () -> Unit,
    pointInteractionMode: String,
    onPointInteractionModeChanged: (String) -> Unit,
    showPlaneGrid: Boolean,
    onPlaneGridChanged: (Boolean) -> Unit,
    showTestObject: Boolean,
    onTestObjectChanged: (Boolean) -> Unit,
    testObjectTranslationX: Float,
    testObjectTranslationY: Float,
    testObjectTranslationZ: Float,
    testObjectScale: Float,
    testObjectRotationX: Float,
    testObjectRotationY: Float,
    testObjectRotationZ: Float,
    onTestObjectTranslationChanged: (Float, Float, Float) -> Unit,
    onTestObjectScaleChanged: (Float) -> Unit,
    onTestObjectRotationChanged: (Float, Float, Float) -> Unit,
    onResetTestObjectTransform: () -> Unit,
    planeGridTranslationX: Float,
    planeGridTranslationY: Float,
    planeGridTranslationZ: Float,
    planeGridScale: Float,
    onPlaneGridScaleChanged: (Float) -> Unit,
    planeGridRotationX: Float,
    planeGridRotationY: Float,
    planeGridRotationZ: Float,
    onPlaneGridTranslationChanged: (Float, Float, Float) -> Unit,
    onPlaneGridRotationChanged: (Float, Float, Float) -> Unit,
    onResetPlaneGridTransform: () -> Unit,
    onAnchorPositionChanged: (Double, Double, Double) -> Unit,
    onAnchorAxisLengthChanged: (Double) -> Unit,
    onAnchorLineWidthChanged: (Float) -> Unit,
    onResetAnchor: () -> Unit,
    showTracks: Boolean,
    showMotionPlanarPoints: Boolean,
    onMotionPlanarPointsChanged: (Boolean) -> Unit,
    markerColorArgb: Int,
    markerSizeDp: Float,
    markerOutline: Boolean,
    markerOpacity: Float,
    popupTransparency: Float,
    onPopupTransparencyChanged: (Boolean) -> Unit,
    motionPinRotationDegrees: Float,
    onMotionPinRotationChanged: (Float) -> Unit,
    onMarkerColorChanged: (Int) -> Unit,
    onMarkerSizeChanged: (Float) -> Unit,
    onMarkerOutlineChanged: (Boolean) -> Unit,
    onMarkerOpacityChanged: (Float) -> Unit,
    onTracksChanged: (Boolean) -> Unit,
    onDismiss: () -> Unit
) {
    var dragOffset by remember(title) { mutableStateOf(Offset.Zero) }
    var xText by remember(title, anchorX) { mutableStateOf(anchorX.toString()) }
    var yText by remember(title, anchorY) { mutableStateOf(anchorY.toString()) }
    var zText by remember(title, anchorZ) { mutableStateOf(anchorZ.toString()) }

    Box(
        Modifier.fillMaxSize().background(Color.Black.copy(alpha = 0.60f * (1f - popupTransparency.coerceIn(0f, 1f)))).clickable(onClick = onDismiss),
        contentAlignment = Alignment.Center
    ) {
        Column(
            Modifier.offset { IntOffset(dragOffset.x.roundToInt(), dragOffset.y.roundToInt()) }
                .graphicsLayer { alpha = 1f - popupTransparency.coerceIn(0f, 1f) }
                .clickable(interactionSource = remember { MutableInteractionSource() }, indication = null) { }
                .fillMaxWidth(0.88f)
                .clip(RoundedCornerShape(14.dp))
                .background(PanelBackground.copy(alpha = 1f - popupTransparency.coerceIn(0f, 0.85f)))
        ) {
            Row(
                Modifier.fillMaxWidth().height(52.dp).background(PanelSurfaceRaised.copy(alpha = 1f - popupTransparency.coerceIn(0f, 0.85f)))
                    .pointerInput(title) {
                        detectDragGestures { change, amount ->
                            change.consume()
                            dragOffset += amount
                        }
                    }
                    .padding(horizontal = 14.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(title, color = TextPrimary, fontSize = 15.sp, modifier = Modifier.weight(1f))
                Icon(Icons.Outlined.Close, contentDescription = "Close", tint = TextSecondary,
                    modifier = Modifier.size(22.dp).clickable(onClick = onDismiss))
            }
            Column(
                Modifier.fillMaxWidth().verticalScroll(rememberScrollState()).padding(14.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                if (title == "Planar Tracker" || title == "Motion Tracker") {
                    Text("POINT EDITING", color = AccentPrimary, fontSize = 11.sp)
                    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        listOf("SELECT" to "Select", "ADD" to "Add Point").forEach { (mode, label) ->
                            val selected = pointInteractionMode == mode
                            Box(
                                Modifier.weight(1f).clip(RoundedCornerShape(9.dp))
                                    .background(if (selected) AccentPrimary.copy(alpha = 0.22f) else PanelSurfaceRaised)
                                    .border(1.dp, if (selected) AccentPrimary else PanelBorder, RoundedCornerShape(9.dp))
                                    .clickable { onPointInteractionModeChanged(mode) }
                                    .padding(vertical = 12.dp),
                                contentAlignment = Alignment.Center
                            ) {
                                Text(if (selected) "✓ $label" else label,
                                    color = if (selected) AccentPrimary else TextPrimary, fontSize = 12.sp)
                            }
                        }
                    }
                    Text(
                        if (pointInteractionMode == "ADD")
                            "Add mode: tap empty footage to add points. Switch to Select to move or delete existing points."
                        else
                            "Tap an existing point to select or move it. Empty-space taps will not add points.",
                        color = TextSecondary, fontSize = 10.sp
                    )
                }

                if (title == "Planar Tracker") {
                    Text("SURFACE SELECTION", color = AccentPrimary, fontSize = 11.sp)
                    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        listOf("Rectangle", "Polygon", "Manual Points").forEach { tool ->
                            val selected = planarSelectionTool == tool
                            val label = if (tool == "Manual Points") "Circle Search" else tool
                            Box(
                                Modifier.weight(1f).clip(RoundedCornerShape(9.dp))
                                    .background(if (selected) AccentPrimary.copy(alpha = 0.22f) else PanelSurfaceRaised)
                                    .border(1.dp, if (selected) AccentPrimary else PanelBorder, RoundedCornerShape(9.dp))
                                    .clickable { onPlanarSelectionToolChanged(tool) }
                                    .padding(vertical = 12.dp),
                                contentAlignment = Alignment.Center
                            ) {
                                Text(if (selected) "✓ $label" else label,
                                    color = if (selected) AccentPrimary else TextPrimary, fontSize = 12.sp)
                            }
                        }
                    }
                    Text(
                        when (planarSelectionTool) {
                            "Rectangle" -> "Tap two opposite corners on the footage."
                            "Manual Points" -> "Add one or more points on the features you want to track. Track them individually, then add more points to build a stronger planar solve."
                            else -> "Tap three or more corners, then finish the polygon."
                        },
                        color = TextSecondary, fontSize = 11.sp
                    )
                    if (planarSelectionTool == "Manual Points") {
                        Text("Selected Circle Search points · $planarPointCount", color = Color(0xFF42E6A4), fontSize = 12.sp)
                        Text("CIRCLE SEARCH", color = AccentPrimary, fontSize = 11.sp)
                        Text("Search radius · ${planarManualSearchRadiusPx.toInt()} px", color = TextPrimary, fontSize = 12.sp)
                        Slider(
                            value = planarManualSearchRadiusPx.coerceIn(12f, 240f),
                            onValueChange = onPlanarManualSearchRadiusChanged,
                            valueRange = 12f..240f
                        )
                        Text(
                            "Each manual seed uses the Planar tracker's existing circular feature search. This adjusts its radius; the tracking algorithm is unchanged.",
                            color = TextSecondary, fontSize = 10.sp
                        )
                    } else {
                        Text("Surface boundary points · $planarPointCount", color = TextPrimary, fontSize = 12.sp)
                        Text("Manual seed points · $planarManualPointCount", color = Color(0xFF42E6A4), fontSize = 12.sp)
                    }
                    Text("PLANAR TRACKING ENGINE", color = AccentPrimary, fontSize = 11.sp)
                    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        listOf("OpenCV", "OpenCV + COLMAP SIFT").forEach { engine ->
                            val selected = planarFeatureMode == engine
                            Box(
                                Modifier.weight(1f).clip(RoundedCornerShape(9.dp))
                                    .background(if (selected) AccentPrimary.copy(alpha = 0.22f) else PanelSurfaceRaised)
                                    .border(1.dp, if (selected) AccentPrimary else PanelBorder, RoundedCornerShape(9.dp))
                                    .clickable { onPlanarFeatureModeChanged(engine) }
                                    .padding(horizontal = 7.dp, vertical = 12.dp),
                                contentAlignment = Alignment.Center
                            ) {
                                Text(if (selected) "✓ $engine" else engine,
                                    color = if (selected) AccentPrimary else TextPrimary, fontSize = 10.sp)
                            }
                        }
                    }
                    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                        if (planarSelectionTool != "Manual Points") {
                            Text("Finish polygon", color = AccentPrimary, fontSize = 11.sp,
                                modifier = Modifier.clickable(onClick = onPlanarFinishPolygon).padding(5.dp))
                        }
                        Text("Clear surface", color = Color(0xFFFF7A83), fontSize = 11.sp,
                            modifier = Modifier.clickable(onClick = onPlanarClearSurface).padding(5.dp))
                    }
                } else if (title == "3D Cam Tracker") {
                    Text("3D TRACKING ENGINE", color = AccentPrimary, fontSize = 11.sp)
                    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        listOf(ReconstructionMode.GLOBAL to "Global", ReconstructionMode.CUSTOM to "Custom").forEach { (mode, label) ->
                            val selected = reconstructionMode == mode
                            Box(
                                Modifier.weight(1f).clip(RoundedCornerShape(9.dp))
                                    .background(if (selected) AccentPrimary.copy(alpha = 0.22f) else PanelSurfaceRaised)
                                    .border(1.dp, if (selected) AccentPrimary else PanelBorder, RoundedCornerShape(9.dp))
                                    .clickable { onReconstructionModeChanged(mode) }
                                    .padding(vertical = 12.dp),
                                contentAlignment = Alignment.Center
                            ) {
                                Text(if (selected) "✓ $label" else label,
                                    color = if (selected) AccentPrimary else TextPrimary, fontSize = 12.sp)
                            }
                        }
                    }
                    Text("3D CAMERA TRACKER DISPLAY", color = AccentPrimary, fontSize = 11.sp)
                    PopupSwitch("Show camera feature tracks", showTracks, onTracksChanged)
                    PopupSwitch("Show world anchor", showAnchor, onAnchorChanged)
                    Text("Anchor axis length · ${String.format(java.util.Locale.US, "%.3f", anchorAxisLength)} units",
                        color = TextPrimary, fontSize = 12.sp)
                    PopupSlider(
                        label = "Anchor axis length",
                        value = anchorAxisLength.toFloat().coerceIn(0.001f, 1f),
                        onValueChange = { onAnchorAxisLengthChanged(it.toDouble()) },
                        valueRange = 0.001f..1f,

                    
                        onDraggingChanged = onPopupTransparencyChanged)
                    Text("Anchor axis thickness · ${String.format(java.util.Locale.US, "%.1f", anchorLineWidthDp)} dp",
                        color = TextPrimary, fontSize = 12.sp)
                    PopupSlider(
                        label = "Anchor axis thickness",
                        value = anchorLineWidthDp.coerceIn(1f, 5f),
                        onValueChange = { onAnchorLineWidthChanged(it) },
                        valueRange = 1f..5f,

                    
                        onDraggingChanged = onPopupTransparencyChanged)
                } else if (title == "Motion Tracker") {
                    Text("MOTION SEARCH METHOD", color = AccentPrimary, fontSize = 11.sp)
                    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        listOf(MotionSearchMode.POINT to "Point search", MotionSearchMode.CIRCLE to "Circle search").forEach { (mode, label) ->
                            val selected = motionSearchMode == mode
                            Box(
                                Modifier.weight(1f).clip(RoundedCornerShape(9.dp))
                                    .background(if (selected) AccentPrimary.copy(alpha = 0.22f) else PanelSurfaceRaised)
                                    .border(1.dp, if (selected) AccentPrimary else PanelBorder, RoundedCornerShape(9.dp))
                                    .clickable { onMotionSearchModeChanged(mode) }
                                    .padding(horizontal = 8.dp, vertical = 13.dp),
                                contentAlignment = Alignment.Center
                            ) {
                                Text(if (selected) "✓ $label" else label,
                                    color = if (selected) AccentPrimary else TextPrimary, fontSize = 11.sp)
                            }
                        }
                    }
                    Text(
                        if (motionSearchMode == MotionSearchMode.CIRCLE)
                            "Tracks multiple image features inside the circle and estimates the centre from their shared movement."
                        else "Tracks the selected centre point using local optical flow with optional descriptor recovery.",
                        color = TextSecondary, fontSize = 11.sp
                    )
                    if (motionSearchMode == MotionSearchMode.POINT) {
                        Text("MOTION TRACKING ENGINE", color = AccentPrimary, fontSize = 11.sp)
                        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            listOf(false to "OpenCV (LK)", true to "OpenCV + COLMAP SIFT").forEach { (enabled, label) ->
                                val selected = colmapRecoveryEnabled == enabled
                                Box(
                                    Modifier.weight(1f).clip(RoundedCornerShape(9.dp))
                                        .background(if (selected) AccentPrimary.copy(alpha = 0.22f) else PanelSurfaceRaised)
                                        .border(1.dp, if (selected) AccentPrimary else PanelBorder, RoundedCornerShape(9.dp))
                                        .clickable { onColmapRecoveryChanged(enabled) }
                                        .padding(horizontal = 7.dp, vertical = 11.dp),
                                    contentAlignment = Alignment.Center
                                ) {
                                    Text(if (selected) "✓ $label" else label,
                                        color = if (selected) AccentPrimary else TextPrimary, fontSize = 10.sp)
                                }
                            }
                        }
                        Text("COLMAP SIFT assists point matching and recovery; OpenCV Lucas–Kanade remains the primary tracker.", color = TextSecondary, fontSize = 10.sp)
                    } else {
                        Text("CIRCLE SEARCH ENGINE", color = AccentPrimary, fontSize = 11.sp)
                        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            listOf(false to "OpenCV", true to "OpenCV + COLMAP SIFT").forEach { (enabled, label) ->
                                val selected = colmapRecoveryEnabled == enabled
                                Box(
                                    Modifier.weight(1f).clip(RoundedCornerShape(9.dp))
                                        .background(if (selected) AccentPrimary.copy(alpha = 0.22f) else PanelSurfaceRaised)
                                        .border(1.dp, if (selected) AccentPrimary else PanelBorder, RoundedCornerShape(9.dp))
                                        .clickable { onColmapRecoveryChanged(enabled) }
                                        .padding(horizontal = 7.dp, vertical = 11.dp),
                                    contentAlignment = Alignment.Center
                                ) {
                                    Text(if (selected) "✓ $label" else label,
                                        color = if (selected) AccentPrimary else TextPrimary, fontSize = 10.sp)
                                }
                            }
                        }
                        Text("OpenCV tracks the circle's feature cloud with optical flow. COLMAP SIFT adds descriptor matching and multi-feature recovery; LK remains the frame-to-frame tracker.", color = TextSecondary, fontSize = 10.sp)
                    }
                    Text("Tracking range · frame $currentFrame to ${motionTrackEndFrame + 1}", color = TextPrimary, fontSize = 12.sp)
                    val rangeStart = currentFrame.coerceIn(1, frameCount.coerceAtLeast(1))
                    val rangeEnd = frameCount.coerceAtLeast(rangeStart + 1)
                    PopupSlider(
                        label = "Motion tracking range end",
                        value = (motionTrackEndFrame + 1).toFloat().coerceIn(rangeStart.toFloat(), rangeEnd.toFloat()),
                        onValueChange = { onMotionTrackEndFrameChanged(it.roundToInt() - 1) },
                        valueRange = rangeStart.toFloat()..rangeEnd.toFloat(),

                    
                        onDraggingChanged = onPopupTransparencyChanged)
                    Text("Search region radius · ${motionSearchRadiusPx.toInt()} px", color = TextPrimary, fontSize = 12.sp)
                    PopupSlider(
                        label = "Search region radius",
                        value = motionSearchRadiusPx.coerceIn(12f, 240f),
                        onValueChange = onMotionSearchRadiusChanged,
                        valueRange = 12f..240f,
                        onDraggingChanged = onPopupTransparencyChanged)
                    TextButton(onClick = onClearMotionPoints) {
                        Text("Clear motion tracks", color = Color(0xFFFF7A83))
                    }
                } else if (title == "Anchor") {
                    PopupSwitch("Show world anchor", showAnchor, onAnchorChanged)
                    Text("WORLD POSITION", color = TextSecondary, fontSize = 11.sp)
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        OutlinedTextField(
                            value = xText, onValueChange = {
                                xText = it
                                it.toDoubleOrNull()?.let { x ->
                                    onAnchorPositionChanged(x, yText.toDoubleOrNull() ?: anchorY, zText.toDoubleOrNull() ?: anchorZ)
                                }
                            },
                            label = { Text("X") }, singleLine = true,
                            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal),
                            modifier = Modifier.weight(1f)
                        )
                        OutlinedTextField(
                            value = yText, onValueChange = {
                                yText = it
                                it.toDoubleOrNull()?.let { y ->
                                    onAnchorPositionChanged(xText.toDoubleOrNull() ?: anchorX, y, zText.toDoubleOrNull() ?: anchorZ)
                                }
                            },
                            label = { Text("Y") }, singleLine = true,
                            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal),
                            modifier = Modifier.weight(1f)
                        )
                        OutlinedTextField(
                            value = zText, onValueChange = {
                                zText = it
                                it.toDoubleOrNull()?.let { z ->
                                    onAnchorPositionChanged(xText.toDoubleOrNull() ?: anchorX, yText.toDoubleOrNull() ?: anchorY, z)
                                }
                            },
                            label = { Text("Z") }, singleLine = true,
                            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal),
                            modifier = Modifier.weight(1f)
                        )
                    }
                    Text("Axis length · ${String.format(java.util.Locale.US, "%.3f", anchorAxisLength)} units",
                        color = TextPrimary, fontSize = 12.sp)
                    PopupSlider(
                        label = "Axis length",
                        value = anchorAxisLength.toFloat().coerceIn(0.001f, 1f),
                        onValueChange = { onAnchorAxisLengthChanged(it.toDouble()) },
                        valueRange = 0.001f..1f,

                    
                        onDraggingChanged = onPopupTransparencyChanged)
                    Text("Logo rotation X · ${logoRotationX.toInt()}°", color = TextPrimary, fontSize = 12.sp)
                    PopupSlider(label = "Logo rotation X", value = logoRotationX.coerceIn(-180f, 180f),
                        onValueChange = { onLogoRotationChanged(it, logoRotationY, logoRotationZ) },
                        valueRange = -180f..180f, onDraggingChanged = onPopupTransparencyChanged)
                    Text("Logo rotation Y · ${logoRotationY.toInt()}°", color = TextPrimary, fontSize = 12.sp)
                    PopupSlider(label = "Logo rotation Y", value = logoRotationY.coerceIn(-180f, 180f),
                        onValueChange = { onLogoRotationChanged(logoRotationX, it, logoRotationZ) },
                        valueRange = -180f..180f, onDraggingChanged = onPopupTransparencyChanged)
                    Text("Logo rotation Z · ${logoRotationZ.toInt()}°", color = TextPrimary, fontSize = 12.sp)
                    PopupSlider(label = "Logo rotation Z", value = logoRotationZ.coerceIn(-180f, 180f),
                        onValueChange = { onLogoRotationChanged(logoRotationX, logoRotationY, it) },
                        valueRange = -180f..180f, onDraggingChanged = onPopupTransparencyChanged)
                    Text("Axis thickness · ${String.format(java.util.Locale.US, "%.1f", anchorLineWidthDp)} dp",
                        color = TextPrimary, fontSize = 12.sp)
                    PopupSlider(
                        label = "Axis thickness",
                        value = anchorLineWidthDp.coerceIn(1f, 5f),
                        onValueChange = onAnchorLineWidthChanged,
                        valueRange = 1f..5f,

                    
                        onDraggingChanged = onPopupTransparencyChanged)
                    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                        Text("X red · Y green · Z blue", color = TextSecondary, fontSize = 11.sp, modifier = Modifier.weight(1f))
                        Text("$anchorSegmentCount axes", color = AccentPrimary, fontSize = 11.sp)
                    }
                    TextButton(onClick = {
                        xText = defaultAnchorX.toString()
                        yText = defaultAnchorY.toString()
                        zText = defaultAnchorZ.toString()
                        onResetAnchor()
                    }) { Text("Reset to detected anchor", color = AccentPrimary) }
                    Text(
                        "The anchor is a fixed point in the reconstructed world and is projected through each solved camera. XYZ values use relative scene units; absolute scale is not calibrated yet.",
                        color = TextSecondary, fontSize = 11.sp
                    )
                    Text("Marker opacity · ${(markerOpacity * 100).toInt()}%", color = TextPrimary, fontSize = 12.sp)
                    PopupSlider(
                        label = "Marker opacity",
                        value = markerOpacity.coerceIn(0.15f, 1f),
                        onValueChange = onMarkerOpacityChanged,
                        valueRange = 0.15f..1f,

                    
                        onDraggingChanged = onPopupTransparencyChanged)
                } else if (title == "Test Object") {
                    Text("PLANAR TEST OBJECT", color = AccentPrimary, fontSize = 11.sp)
                    PopupSwitch("Show TrackStudio Logo", showPlaneGrid, onPlaneGridChanged)
                    Text(
                        "The TrackStudio wordmark is projected as an image onto the tracked surface. Translation and rotation adjust the logo independently of the tracking points.",
                        color = TextSecondary, fontSize = 10.sp
                    )
                    Text("LOGO TRANSLATION", color = AccentPrimary, fontSize = 11.sp)
                    Text("X · ${String.format(java.util.Locale.US, "%.2f", planeGridTranslationX)}", color = TextPrimary, fontSize = 12.sp)
                    PopupSlider("Logo translation X", planeGridTranslationX, { onPlaneGridTranslationChanged(it, planeGridTranslationY, planeGridTranslationZ) }, -2f..2f, onPopupTransparencyChanged)
                    Text("Y · ${String.format(java.util.Locale.US, "%.2f", planeGridTranslationY)}", color = TextPrimary, fontSize = 12.sp)
                    PopupSlider("Logo translation Y", planeGridTranslationY, { onPlaneGridTranslationChanged(planeGridTranslationX, it, planeGridTranslationZ) }, -2f..2f, onPopupTransparencyChanged)
                    Text("Z / depth · ${String.format(java.util.Locale.US, "%.2f", planeGridTranslationZ)}", color = TextPrimary, fontSize = 12.sp)
                    PopupSlider("Logo depth", planeGridTranslationZ, { onPlaneGridTranslationChanged(planeGridTranslationX, planeGridTranslationY, it) }, -2f..2f, onPopupTransparencyChanged)
                    Text("LOGO SCALE · ${String.format(java.util.Locale.US, "%.2f", planeGridScale)}×", color = TextPrimary, fontSize = 12.sp)
                    PopupSlider("Logo scale", planeGridScale.coerceIn(0.1f, 5f), onPlaneGridScaleChanged, 0.1f..5f, onPopupTransparencyChanged)
                    Text("LOGO ROTATION", color = AccentPrimary, fontSize = 11.sp)
                    Text("Rotation X · ${planeGridRotationX.toInt()}°", color = TextPrimary, fontSize = 12.sp)
                    PopupSlider("Grid rotation X", planeGridRotationX, { onPlaneGridRotationChanged(it, planeGridRotationY, planeGridRotationZ) }, -180f..180f, onPopupTransparencyChanged)
                    Text("Rotation Y · ${planeGridRotationY.toInt()}°", color = TextPrimary, fontSize = 12.sp)
                    PopupSlider("Grid rotation Y", planeGridRotationY, { onPlaneGridRotationChanged(planeGridRotationX, it, planeGridRotationZ) }, -180f..180f, onPopupTransparencyChanged)
                    Text("Rotation Z · ${planeGridRotationZ.toInt()}°", color = TextPrimary, fontSize = 12.sp)
                    PopupSlider("Grid rotation Z", planeGridRotationZ, { onPlaneGridRotationChanged(planeGridRotationX, planeGridRotationY, it) }, -180f..180f, onPopupTransparencyChanged)
                    Text("Translation and rotation are applied in the tracked surface's local preview space. Z uses perspective scale in this 2D viewer; it is not a metric world-depth measurement.", color = TextSecondary, fontSize = 10.sp)
                    Text("Reset logo transform", color = AccentPrimary, fontSize = 12.sp,
                        modifier = Modifier.clickable(onClick = onResetPlaneGridTransform).padding(5.dp))
                    Text("PLANAR MATCH-MOVE TEST OBJECT", color = AccentPrimary, fontSize = 11.sp)
                    PopupSwitch("Show Test Cube", showTestObject, onTestObjectChanged)
                    Text("A perspective cube is projected onto the tracked plane. It follows the planar solve while these controls adjust its local placement.", color = TextSecondary, fontSize = 10.sp)
                    Text("OBJECT TRANSLATION · X ${String.format(java.util.Locale.US, "%.2f", testObjectTranslationX)}", color = TextPrimary, fontSize = 12.sp)
                    PopupSlider("Object translation X", testObjectTranslationX, { onTestObjectTranslationChanged(it, testObjectTranslationY, testObjectTranslationZ) }, -2f..2f, onPopupTransparencyChanged)
                    Text("Y ${String.format(java.util.Locale.US, "%.2f", testObjectTranslationY)}", color = TextPrimary, fontSize = 12.sp)
                    PopupSlider("Object translation Y", testObjectTranslationY, { onTestObjectTranslationChanged(testObjectTranslationX, it, testObjectTranslationZ) }, -2f..2f, onPopupTransparencyChanged)
                    Text("Z / depth ${String.format(java.util.Locale.US, "%.2f", testObjectTranslationZ)}", color = TextPrimary, fontSize = 12.sp)
                    PopupSlider("Object depth", testObjectTranslationZ, { onTestObjectTranslationChanged(testObjectTranslationX, testObjectTranslationY, it) }, -2f..2f, onPopupTransparencyChanged)
                    Text("OBJECT SCALE · ${String.format(java.util.Locale.US, "%.2f", testObjectScale)}×", color = TextPrimary, fontSize = 12.sp)
                    PopupSlider("Object scale", testObjectScale.coerceIn(0.1f, 5f), onTestObjectScaleChanged, 0.1f..5f, onPopupTransparencyChanged)
                    Text("OBJECT ROTATION", color = AccentPrimary, fontSize = 11.sp)
                    Text("X · ${testObjectRotationX.toInt()}°", color = TextPrimary, fontSize = 12.sp)
                    PopupSlider("Object rotation X", testObjectRotationX, { onTestObjectRotationChanged(it, testObjectRotationY, testObjectRotationZ) }, -180f..180f, onPopupTransparencyChanged)
                    Text("Y · ${testObjectRotationY.toInt()}°", color = TextPrimary, fontSize = 12.sp)
                    PopupSlider("Object rotation Y", testObjectRotationY, { onTestObjectRotationChanged(testObjectRotationX, it, testObjectRotationZ) }, -180f..180f, onPopupTransparencyChanged)
                    Text("Z · ${testObjectRotationZ.toInt()}°", color = TextPrimary, fontSize = 12.sp)
                    PopupSlider("Object rotation Z", testObjectRotationZ, { onTestObjectRotationChanged(testObjectRotationX, testObjectRotationY, it) }, -180f..180f, onPopupTransparencyChanged)
                    Text("Reset test object transform", color = AccentPrimary, fontSize = 12.sp,
                        modifier = Modifier.clickable(onClick = onResetTestObjectTransform).padding(5.dp))
                    Text("3D OBJECT", color = AccentPrimary, fontSize = 11.sp)
                    PopupSwitch("Show Push Pin", showAnchorPin, onAnchorPinChanged)
                    Text("Push Pin rotation · ${motionPinRotationDegrees.toInt()}°", color = TextPrimary, fontSize = 12.sp)
                    PopupSlider(
                        label = "Push Pin rotation",
                        value = motionPinRotationDegrees.coerceIn(-180f, 180f),
                        onValueChange = onMotionPinRotationChanged,
                        valueRange = -180f..180f,
                        onDraggingChanged = onPopupTransparencyChanged
                    )
                    Text("Grid and pin visibility are independent of the tracking engine.", color = TextSecondary, fontSize = 10.sp)
                } else {
                    PopupSwitch("Show feature tracks", showTracks, onTracksChanged)
                    Text("MOTION AND PLANAR", color = AccentPrimary, fontSize = 11.sp)
                    PopupSwitch("Show Track Points", showMotionPlanarPoints, onMotionPlanarPointsChanged)
                    Text("Controls the Motion and Planar point markers in the viewer.", color = TextSecondary, fontSize = 10.sp)
                    Text("Marker colour", color = TextPrimary, fontSize = 13.sp)
                    MarkerColourSelector(markerColorArgb, onMarkerColorChanged)
                    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                        Text("Marker size", color = TextPrimary, fontSize = 12.sp, modifier = Modifier.weight(1f))
                        Text("${String.format(java.util.Locale.US, "%.1f", markerSizeDp)} dp", color = AccentPrimary, fontSize = 11.sp)
                    }
                    PopupSlider(
                        label = "Marker size",
                        value = markerSizeDp.coerceIn(2f, 5.5f),
                        onValueChange = onMarkerSizeChanged,
                        valueRange = 2f..5.5f,

                    
                        onDraggingChanged = onPopupTransparencyChanged)
                    PopupSwitch("Dark outline", markerOutline, onMarkerOutlineChanged)
                    Text("Overlay opacity · ${(markerOpacity * 100).toInt()}%", color = TextPrimary, fontSize = 12.sp)
                    PopupSlider(
                        label = "Overlay opacity",
                        value = markerOpacity.coerceIn(0.15f, 1f),
                        onValueChange = onMarkerOpacityChanged,
                        valueRange = 0.15f..1f,

                    
                        onDraggingChanged = onPopupTransparencyChanged)
                    PopupMetric("Frame", "$currentFrame / $frameCount")
                    PopupMetric("Tracked observations on frame", trackPointCount.toString())
                    Text(
                        "These markers are persistent 2D feature observations. A visible marker confirms that a feature was tracked on this frame; it does not by itself prove a valid 3D landmark or camera pose.",
                        color = TextSecondary, fontSize = 11.sp
                    )
                }


            }
        }
    }
}


@Composable
private fun PopupSlider(
    label: String,
    value: Float,
    onValueChange: (Float) -> Unit,
    valueRange: ClosedFloatingPointRange<Float>,
    onDraggingChanged: (Boolean) -> Unit
) {
    val interactionSource = remember { MutableInteractionSource() }
    val isDragged by interactionSource.collectIsDraggedAsState()
    LaunchedEffect(isDragged) { onDraggingChanged(isDragged) }
    Box(Modifier.fillMaxWidth()) {
        Slider(value = value, onValueChange = onValueChange, valueRange = valueRange, interactionSource = interactionSource)
    }
}

@Composable
internal fun MarkerColourSelector(selectedArgb: Int, onSelected: (Int) -> Unit) {
    val colours = listOf(0xFF00E5FF.toInt(), 0xFFFFD740.toInt(), 0xFF76FF03.toInt(), 0xFFFF4081.toInt(), 0xFFB388FF.toInt(), 0xFFFFFFFF.toInt())
    val currentSelectedArgb by rememberUpdatedState(selectedArgb)
    fun chooseHue(position: Offset, width: Float, height: Float) {
        val dx = position.x - width * 0.5f
        val dy = position.y - height * 0.5f
        val hue = ((Math.toDegrees(atan2(dy.toDouble(), dx.toDouble())) + 360.0) % 360.0).toFloat()
        val hsv = FloatArray(3)
        AndroidColor.colorToHSV(currentSelectedArgb, hsv)
        hsv[0] = hue
        hsv[1] = maxOf(hsv[1], 0.85f)
        hsv[2] = maxOf(hsv[2], 0.95f)
        onSelected(AndroidColor.HSVToColor(hsv))
    }
    Column(verticalArrangement = Arrangement.spacedBy(9.dp)) {
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            Canvas(Modifier.size(112.dp)
                .pointerInput(Unit) {
                    detectDragGestures { change, _ ->
                        change.consume()
                        chooseHue(change.position, size.width.toFloat(), size.height.toFloat())
                    }
                }
                .pointerInput(Unit) {
                    detectTapGestures { position ->
                        chooseHue(position, size.width.toFloat(), size.height.toFloat())
                    }
                }
            ) {
                val ringRadius = size.minDimension * 0.5f - 9.dp.toPx()
                drawCircle(
                    brush = Brush.sweepGradient(listOf(Color.Red, Color(0xFFFF00A8), Color.Blue, Color.Cyan, Color.Green, Color.Yellow, Color.Red)),
                    radius = ringRadius,
                    style = androidx.compose.ui.graphics.drawscope.Stroke(width = 16.dp.toPx())
                )
                drawCircle(Color(selectedArgb.toLong() and 0xFFFFFFFFL), radius = 21.dp.toPx())
                drawCircle(Color.White.copy(alpha = 0.9f), radius = 21.dp.toPx(),
                    style = androidx.compose.ui.graphics.drawscope.Stroke(width = 1.dp.toPx()))
            }
            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(5.dp)) {
                Text("Custom colour wheel", color = TextPrimary, fontSize = 12.sp)
                Text("Drag around the ring to choose a hue. Current saturation and brightness are preserved.",
                    color = TextSecondary, fontSize = 10.sp)
                Box(Modifier.fillMaxWidth().height(26.dp).clip(RoundedCornerShape(6.dp))
                    .background(Color(selectedArgb.toLong() and 0xFFFFFFFFL)))
            }
        }
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp), verticalAlignment = Alignment.CenterVertically) {
            colours.forEach { argb ->
                val selected = argb == selectedArgb
                Box(Modifier.size(25.dp).clip(CircleShape)
                    .background(Color(argb.toLong() and 0xFFFFFFFFL))
                    .border(if (selected) 2.dp else 1.dp, if (selected) TextPrimary else TextSecondary.copy(alpha = 0.45f), CircleShape)
                    .clickable { onSelected(argb) })
            }
        }
    }
}

@Composable
private fun PopupSwitch(label: String, checked: Boolean, onCheckedChange: (Boolean) -> Unit) {
    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
        Text(label, color = TextPrimary, fontSize = 13.sp, modifier = Modifier.weight(1f))
        Switch(checked = checked, onCheckedChange = onCheckedChange)
    }
}

@Composable
private fun PopupMetric(label: String, value: String) {
    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
        Text(label, color = TextSecondary, fontSize = 12.sp, modifier = Modifier.weight(1f))
        Text(value, color = AccentPrimary, fontSize = 13.sp)
    }
}
