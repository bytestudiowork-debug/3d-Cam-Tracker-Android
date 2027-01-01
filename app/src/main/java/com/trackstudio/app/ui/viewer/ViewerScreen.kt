package com.trackstudio.app.ui.viewer

import android.graphics.Bitmap
import android.graphics.PointF
import android.net.Uri
import androidx.media3.common.MediaItem
import androidx.media3.common.Player
import androidx.media3.exoplayer.ExoPlayer
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Fullscreen
import androidx.compose.material.icons.outlined.FullscreenExit
import androidx.compose.material.icons.outlined.ViewInAr
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import com.trackstudio.app.ui.theme.AccentError
import com.trackstudio.app.ui.theme.AccentPrimary
import com.trackstudio.app.ui.theme.AccentSuccess
import com.trackstudio.app.ui.theme.PanelBackground
import com.trackstudio.app.ui.theme.PanelBorder
import com.trackstudio.app.ui.theme.TextPrimary
import com.trackstudio.app.ui.theme.TextSecondary
import com.trackstudio.app.ui.theme.ViewerBackground
import com.trackstudio.app.tracking.TrackingAnchorSegment
import com.trackstudio.app.tracking.CameraPose
import com.trackstudio.app.tracking.CameraIntrinsics
import com.trackstudio.app.tracking.CameraLandmark
import com.trackstudio.app.tracking.CameraTrackingProgress
import com.trackstudio.app.tracking.ReconstructionMode
import com.trackstudio.app.tracking.PlanarPoint
import com.trackstudio.app.tracking.PlanarSurface
import com.trackstudio.app.tracking.PlanarTrackingMode
import com.trackstudio.app.data.io.VideoFrameTimeline
import com.trackstudio.app.viewmodel.ViewerViewModel
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

private data class TrackedCleanupStroke(
    val frameIndex: Int,
    val points: List<PointF>,
    val radius: Float,
    val color: Int,
    val trackingMode: String,
    val referencePointIds: List<String>,
    val referencePoints: List<PointF>
)

@Composable
fun ViewerScreen(
    videoUri: Uri?,
    videoFrameCount: Int,
    videoRotationDegrees: Int,
    viewModel: ViewerViewModel,
    frameUris: List<Uri>,
    trackingFrameUris: List<Uri>,
    sourceWidth: Int,
    sourceHeight: Int,
    fps: Double,
    projectName: String,
    projectId: String,
    videoProxyScale: Float,
    videoProxyQuality: Int,
    onBack: () -> Unit
) {
    val state by viewModel.uiState.collectAsState()
    val context = LocalContext.current
    val videoPlayer = remember(videoUri) { videoUri?.let { ExoPlayer.Builder(context).build() } }
    var isVideoPlayerPlaying by remember(videoUri) { mutableStateOf(false) }
    var videoTimeline by remember(videoUri) { mutableStateOf<VideoFrameTimeline?>(null) }
    // Exact VFR timestamp indexing is deliberately independent of player setup.
    // The video surface can prepare and start immediately while this IO scan runs.
    LaunchedEffect(videoUri) {
        videoTimeline = null
        val uri = videoUri ?: return@LaunchedEffect
        videoTimeline = withContext(Dispatchers.IO) {
            runCatching { VideoFrameTimeline.read(context, uri) }.getOrNull()
        }
    }
    LaunchedEffect(videoPlayer, videoUri, state.videoPlaybackProxyUri) {
        val player = videoPlayer ?: return@LaunchedEffect
        val uri = videoUri ?: return@LaunchedEffect
        val hadMedia = player.mediaItemCount > 0
        val resumePosition = if (hadMedia) player.currentPosition else 0L
        val wasPlaying = player.isPlaying
        val playbackUri = state.videoPlaybackProxyUri ?: uri
        player.setMediaItem(MediaItem.fromUri(playbackUri), resumePosition)
        player.repeatMode = Player.REPEAT_MODE_OFF
        player.playWhenReady = false
        player.prepare()
        if (wasPlaying) player.play()
    }
    fun frameAtVideoPosition(positionMs: Long): Int {
        val mapped = videoTimeline?.frameIndexAtPositionMs(positionMs)
        return (mapped ?: ((positionMs.coerceAtLeast(0L) / 1000.0) * fps).toInt())
            .coerceIn(0, (videoFrameCount - 1).coerceAtLeast(0))
    }
    fun videoPositionForFrame(frame: Int): Long {
        val mapped = videoTimeline?.positionMsForFrame(frame)
        return mapped ?: (frame.coerceAtLeast(0) * 1000.0 / fps.coerceAtLeast(1.0)).toLong()
    }
    DisposableEffect(videoPlayer) {
        val player = videoPlayer
        onDispose { player?.release() }
    }
    DisposableEffect(videoPlayer, videoTimeline) {
        val player = videoPlayer
        if (player == null) return@DisposableEffect onDispose { }
        val listener = object : Player.Listener {
            override fun onIsPlayingChanged(isPlaying: Boolean) {
                isVideoPlayerPlaying = isPlaying
                val frame = frameAtVideoPosition(player.currentPosition)
                viewModel.syncExternalVideoPlayback(frame, isPlaying)
            }
            override fun onPlaybackStateChanged(playbackState: Int) {
                if (playbackState == Player.STATE_ENDED) {
                    isVideoPlayerPlaying = false
                    viewModel.syncExternalVideoPlayback((videoFrameCount - 1).coerceAtLeast(0), false)
                }
            }
        }
        player.addListener(listener)
        onDispose { player.removeListener(listener) }
    }
    val brushScope = rememberCoroutineScope()
    val cameraSolveExportLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.CreateDocument("application/json")
    ) { uri ->
        if (uri != null) viewModel.exportCameraSolve(uri)
    }
    val exportCameraSolve = {
        val safeProjectName = projectName.ifBlank { "camera_solve" }
            .replace(Regex("[^A-Za-z0-9._-]"), "_")
        cameraSolveExportLauncher.launch("${safeProjectName}_camera_solve.json")
    }
    var timelinePoster by remember(projectName, frameUris) {
        mutableStateOf<Bitmap?>(null)
    }

    LaunchedEffect(frameUris, trackingFrameUris, fps, videoUri, videoFrameCount, sourceWidth, sourceHeight, videoRotationDegrees, projectId, videoProxyScale, videoProxyQuality) {
        viewModel.loadSequence(
            frameUris, fps, trackingFrameUris, videoUri, videoFrameCount,
            sourceWidth, sourceHeight, videoRotationDegrees,
            projectId, videoProxyScale, videoProxyQuality
        )
    }

    LaunchedEffect(state.currentBitmap) {
        if (timelinePoster == null && state.currentBitmap != null) {
            timelinePoster = state.currentBitmap
        }
    }

    val lifecycleOwner = LocalLifecycleOwner.current

    DisposableEffect(lifecycleOwner) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_STOP) {
                videoPlayer?.pause()
                viewModel.pause()
                viewModel.saveEditorTrackingResults()
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
    }

    var zoom by remember { mutableFloatStateOf(1f) }
    var fullscreen by remember { mutableStateOf(false) }
    var panelOpen by remember { mutableStateOf(true) }
    var selectedBottomTab by remember { mutableStateOf("Track") }
    var headerMenuOpen by remember { mutableStateOf(false) }
    var showTrackPointsOverlay by remember { mutableStateOf(false) }
    var showMotionPlanarPoints by remember { mutableStateOf(true) }
    var cleanupBrushMode by remember { mutableStateOf("OFF") }
    var cleanupBrushColorArgb by remember { mutableIntStateOf(0xFFFF5252.toInt()) }
    var cleanupBrushColors by remember { mutableStateOf(emptyList<Int>()) }
    var cleanupBrushRadiusPx by remember { mutableFloatStateOf(18f) }
    var cleanupCloneSource by remember { mutableStateOf<Offset?>(null) }
    var cleanupCloneSnapshot by remember { mutableStateOf<Bitmap?>(null) }
    var cleanupFrames by remember { mutableStateOf<Map<Int, Bitmap>>(emptyMap()) }
    val cleanupRenderMutex = remember { Mutex() }
    var cleanupRenderJob by remember { mutableStateOf<kotlinx.coroutines.Job?>(null) }
    var cleanupStrokeRecords by remember { mutableStateOf<List<TrackedCleanupStroke>>(emptyList()) }
    val latestCleanupStrokeRecords = rememberUpdatedState(cleanupStrokeRecords)
    var selectedPlanarManualPointIndex by remember { mutableIntStateOf(-1) }
    var selectedPlanarPointKind by remember { mutableStateOf("manual") }
    // Camera solve results should be visible immediately after a successful solve,
    // including when reopening a project with a saved camera reconstruction.
    LaunchedEffect(state.cameraSolveAvailable) {
        showTrackPointsOverlay = state.cameraSolveAvailable
    }
    var markerColorArgb by remember { mutableIntStateOf(0xFF00E5FF.toInt()) }
    var markerSizeDp by remember { mutableFloatStateOf(3f) }
    var markerOutline by remember { mutableStateOf(false) }
    var markerOpacity by remember { mutableFloatStateOf(0.78f) }
    var popupTransparency by remember { mutableFloatStateOf(0f) }
    var motionPinRotationDegrees by remember { mutableFloatStateOf(0f) }
    var showAnchorOverlay by remember { mutableStateOf(false) }
    var showAnchorPin by remember { mutableStateOf(false) }
    var showPlaneGrid by remember { mutableStateOf(false) }
    var showTestObject by remember { mutableStateOf(false) }
    var testObjectTranslationX by remember { mutableFloatStateOf(0f) }
    var testObjectTranslationY by remember { mutableFloatStateOf(0f) }
    var testObjectTranslationZ by remember { mutableFloatStateOf(0f) }
    var testObjectScale by remember { mutableFloatStateOf(1f) }
    var testObjectRotationX by remember { mutableFloatStateOf(0f) }
    var testObjectRotationY by remember { mutableFloatStateOf(0f) }
    var testObjectRotationZ by remember { mutableFloatStateOf(0f) }
    var planeGridTranslationX by remember { mutableFloatStateOf(0f) }
    var planeGridTranslationY by remember { mutableFloatStateOf(0f) }
    var planeGridTranslationZ by remember { mutableFloatStateOf(0f) }
    var planeGridScale by remember { mutableFloatStateOf(1f) }
    var planeGridRotationX by remember { mutableFloatStateOf(0f) }
    var planeGridRotationY by remember { mutableFloatStateOf(0f) }
    var planeGridRotationZ by remember { mutableFloatStateOf(0f) }
    var trackingMarkerStyle by remember { mutableStateOf("PIN") }
    var logoRotationX by remember { mutableFloatStateOf(0f) }
    var logoRotationY by remember { mutableFloatStateOf(0f) }
    var logoRotationZ by remember { mutableFloatStateOf(0f) }
    var colmapRecoveryEnabled by remember { mutableStateOf(false) }
    var motionTrackEndFrame by remember { mutableIntStateOf(0) }
    LaunchedEffect(state.playback.frameCount) {
        motionTrackEndFrame = (state.playback.frameCount - 1).coerceAtLeast(0)
    }
    var anchorLineWidthDp by remember { mutableFloatStateOf(2.2f) }
    var activeToolPopup by remember { mutableStateOf<String?>(null) }
    var manualTrackingActive by remember { mutableStateOf(false) }
    var showReconstructionViewport by remember { mutableStateOf(false) }
    var selectedTrackingMode by remember { mutableStateOf("3D Cam Track") }
    // The selected tool is user-owned state. A previously completed tracker restored
    // from disk must never override the tool the user opens in this session.
    var motionSearchMode by remember { mutableStateOf(com.trackstudio.app.motion.model.MotionSearchMode.POINT) }
    var motionSearchRadiusPx by remember { mutableFloatStateOf(36f) }
    var selectedMotionPointId by remember { mutableStateOf<String?>(null) }
    // Selection is the safe default: empty-space taps only add points in explicit Add mode.
    var pointInteractionMode by remember { mutableStateOf("SELECT") }
    var planarSelectionTool by remember { mutableStateOf("Rectangle") }
    var planarDragHistoryGroup by remember { mutableStateOf("") }
    var planarDragEditedPoints by remember { mutableStateOf<List<PlanarPoint>>(emptyList()) }
    var planarFeatureMode by remember { mutableStateOf("OpenCV") }
    var planarManualSearchRadiusPx by remember { mutableFloatStateOf(36f) }
    var planarSurface by remember { mutableStateOf<PlanarSurface?>(null) }
    var pendingPlanarKeyframeInterval by remember { mutableStateOf<Pair<Int, Int>?>(null) }
    var planarKeyframeRecoveryActive by remember { mutableStateOf(false) }
    var pendingMotionKeyframeInterval by remember { mutableStateOf<Pair<String, Pair<Int, Int>>?>(null) }
    LaunchedEffect(state.overlaySettings) {
        val settings = state.overlaySettings
        cleanupBrushMode = settings.cleanupBrushMode
        cleanupBrushColorArgb = settings.cleanupBrushColorArgb
        cleanupBrushColors = settings.cleanupBrushColors
        cleanupBrushRadiusPx = settings.cleanupBrushRadiusPx
        markerColorArgb = settings.markerColorArgb
        markerSizeDp = settings.markerSizeDp
        markerOutline = settings.markerOutline
        markerOpacity = settings.markerOpacity
        motionPinRotationDegrees = settings.motionPinRotationDegrees
        showAnchorOverlay = settings.showAnchorOverlay
        showAnchorPin = settings.showAnchorPin
        showPlaneGrid = settings.showPlaneGrid
        showTestObject = settings.showTestObject
        testObjectTranslationX = settings.testObjectTranslationX
        testObjectTranslationY = settings.testObjectTranslationY
        testObjectTranslationZ = settings.testObjectTranslationZ
        testObjectScale = settings.testObjectScale
        testObjectRotationX = settings.testObjectRotationX
        testObjectRotationY = settings.testObjectRotationY
        testObjectRotationZ = settings.testObjectRotationZ
        planeGridTranslationX = settings.planeGridTranslationX
        planeGridTranslationY = settings.planeGridTranslationY
        planeGridTranslationZ = settings.planeGridTranslationZ
        planeGridScale = settings.planeGridScale
        planeGridRotationX = settings.planeGridRotationX
        planeGridRotationY = settings.planeGridRotationY
        planeGridRotationZ = settings.planeGridRotationZ
        trackingMarkerStyle = settings.trackingMarkerStyle
        logoRotationX = settings.logoRotationX
        logoRotationY = settings.logoRotationY
        logoRotationZ = settings.logoRotationZ
        anchorLineWidthDp = settings.anchorLineWidthDp
        motionSearchRadiusPx = settings.motionSearchRadiusPx
        planarManualSearchRadiusPx = settings.planarManualSearchRadiusPx
        showMotionPlanarPoints = settings.showMotionPlanarPoints
        showTrackPointsOverlay = settings.showTrackPointsOverlay
    }
    LaunchedEffect(state.playback.currentFrame) {
        cleanupCloneSource = null
        cleanupCloneSnapshot = null
    }
    LaunchedEffect(state.planarDraftPoints) {
        planarSurface = runCatching { PlanarSurface(state.planarDraftPoints) }.getOrNull()
    }
    LaunchedEffect(pendingMotionKeyframeInterval) {
        val pending = pendingMotionKeyframeInterval ?: return@LaunchedEffect
        val (pointId, interval) = pending
        val (startFrame, endFrame) = interval
        if (endFrame <= startFrame || state.isMotionTracking) {
            pendingMotionKeyframeInterval = null
            return@LaunchedEffect
        }
        viewModel.pause()
        viewModel.seekTo(startFrame)
        viewModel.uiState.first {
            it.playback.currentFrame == startFrame && it.currentBitmap != null
        }
        viewModel.startMotionAutoTrack(useColmapRecovery = colmapRecoveryEnabled, pointId = pointId, endFrameInclusive = endFrame)
        pendingMotionKeyframeInterval = null
    }
    LaunchedEffect(state.isPlanarTracking, planarKeyframeRecoveryActive) {
        if (planarKeyframeRecoveryActive && !state.isPlanarTracking) {
            planarKeyframeRecoveryActive = false
        }
    }
    LaunchedEffect(pendingPlanarKeyframeInterval, planarSelectionTool, planarFeatureMode) {
        val interval = pendingPlanarKeyframeInterval ?: return@LaunchedEffect
        val (startFrame, endFrame) = interval
        if (endFrame <= startFrame || state.isPlanarTracking) {
            pendingPlanarKeyframeInterval = null
            return@LaunchedEffect
        }
        // Resolve the interval from its earlier manual anchor without seeking
        // the visible playhead. The tracker decodes its own seed frame off-screen.
        val startState = viewModel.uiState.value
        val pointBased = planarSelectionTool == "Manual Points"
        val seedPoints = com.trackstudio.app.viewmodel.PlanarTrackSeedResolver.resolve(
            frameIndex = startFrame,
            frameBoundaries = startState.planarBoundariesByFrame,
            keyframes = startState.editorKeyframes,
            minimumPointCount = if (pointBased) 4 else 3
        )
        if (seedPoints == null) {
            viewModel.setPlanarTrackingError("The starting keyframe does not contain enough valid planar points to track this interval.")
            pendingPlanarKeyframeInterval = null
            return@LaunchedEffect
        }
        val trackingMode = if (planarFeatureMode == "OpenCV + COLMAP SIFT") {
            PlanarTrackingMode.OPENCV_COLMAP_SIFT
        } else PlanarTrackingMode.OPENCV
        planarKeyframeRecoveryActive = true
        if (pointBased) {
            viewModel.startPlanarAutoTrack(
                surface = null,
                mode = trackingMode,
                manualPoints = seedPoints,
                manualSearchRadiusPx = planarManualSearchRadiusPx,
                endFrameInclusive = endFrame,
                startFrameOverride = startFrame,
                publishPreviewFrames = false
            )
        } else {
            val surface = runCatching { PlanarSurface(seedPoints) }.getOrNull()
            if (surface == null) {
                viewModel.setPlanarTrackingError("The starting keyframe is not a valid planar surface.")
                pendingPlanarKeyframeInterval = null
            } else {
                viewModel.startPlanarAutoTrack(
                    surface = surface,
                    mode = trackingMode,
                    endFrameInclusive = endFrame,
                    startFrameOverride = startFrame,
                    publishPreviewFrames = false
                )
            }
        }
        pendingPlanarKeyframeInterval = null
    }
    // Circle Search seeds are stored separately from polygon/rectangle drafts.
    // Restore the corresponding display/edit mode when reopening a project.
    LaunchedEffect(projectId, state.planarManualPoints, state.planarDraftPoints) {
        if (state.planarManualPoints.isNotEmpty() && state.planarDraftPoints.isEmpty()) {
            planarSelectionTool = "Manual Points"
        }
    }
    val currentPlanarKeyframeBoundary = remember(
        state.editorKeyframes, state.planarBoundariesByFrame, state.playback.currentFrame
    ) {
        com.trackstudio.app.viewmodel.PlanarTrackSeedResolver.resolve(
            frameIndex = state.playback.currentFrame,
            frameBoundaries = state.planarBoundariesByFrame,
            keyframes = state.editorKeyframes,
            minimumPointCount = 3
        ).orEmpty()
    }
    // Manual Circle Search points are an editable collection, not a resolved
    // tracked boundary. Always prefer this live collection (even while it has
    // fewer than four seeds) so every placement appends to the points on screen.
    // Only fall back to resolved tracking data when no manual points exist.
    val currentPlanarManualSeedPoints = remember(
        state.editorKeyframes, state.planarBoundariesByFrame,
        state.planarManualPoints, state.playback.currentFrame,
        state.isPlanarTracking, state.lastCompletedTrackingMode
    ) {
        run {
            com.trackstudio.app.viewmodel.PlanarTrackDisplayResolver.resolve(
                frameIndex = state.playback.currentFrame,
                frameBoundaries = state.planarBoundariesByFrame,
                keyframes = state.editorKeyframes,
                manualSeedPoints = state.planarManualPoints
            )
        }
    }
    LaunchedEffect(state.motionPoints, selectedMotionPointId) {
        if (selectedMotionPointId != null && state.motionPoints.none { it.id == selectedMotionPointId }) {
            selectedMotionPointId = null
        }
    }
    fun isInsidePlanarSurface(point: PlanarPoint, boundary: List<PlanarPoint>): Boolean {
        var inside = false
        var j = boundary.lastIndex
        for (i in boundary.indices) {
            val a = boundary[i]
            val b = boundary[j]
            if ((a.y > point.y) != (b.y > point.y) && point.x < (b.x - a.x) * (point.y - a.y) / (b.y - a.y) + a.x) inside = !inside
            j = i
        }
        return inside
    }
    fun addPlanarSelectionPoint(viewerX: Float, viewerY: Float) {
        val bitmap = state.currentBitmap ?: return
        val trackingWidth = if (videoUri != null) (sourceWidth * viewModel.planarVideoTrackingScale).toInt().coerceAtLeast(1) else bitmap.width
        val trackingHeight = if (videoUri != null) (sourceHeight * viewModel.planarVideoTrackingScale).toInt().coerceAtLeast(1) else bitmap.height
        val point = PlanarPoint(
            viewerX.toDouble() * trackingWidth / bitmap.width,
            viewerY.toDouble() * trackingHeight / bitmap.height
        )
        // Existing-point taps are consumed by ViewerCanvas's screen-space hit test.
        // Do not use a second fixed image-pixel radius here: it blocks legitimate
        // blank-space additions at some zoom levels.
        if (planarSelectionTool == "Manual Points") {
            if (point.x >= 0.0 && point.y >= 0.0 &&
                point.x < trackingWidth && point.y < trackingHeight) {
                // The ViewModel appends using its latest state; rapid taps cannot
                // reuse a stale Compose list and replace the previous marker.
                viewModel.appendPlanarManualPoint(point, state.playback.currentFrame)
                planarSurface = null
            }
        } else if (planarSelectionTool == "Rectangle") {
            if (state.planarDraftPoints.isEmpty()) {
                viewModel.setPlanarDraftPoints(listOf(point), "planar_rectangle_first_${java.util.UUID.randomUUID()}")
                planarSurface = null
            } else {
                val first = state.planarDraftPoints.first()
                val left = minOf(first.x, point.x)
                val right = maxOf(first.x, point.x)
                val top = minOf(first.y, point.y)
                val bottom = maxOf(first.y, point.y)
                runCatching { PlanarSurface.rectangle(left, top, right, bottom) }
                    .onSuccess { planarSurface = it; viewModel.setPlanarDraftPoints(it.boundary, "planar_rectangle_finish_${java.util.UUID.randomUUID()}") }
                    .onFailure { planarSurface = null }
            }
        } else {
            val frame = state.playback.currentFrame
            val existingBoundary = currentPlanarKeyframeBoundary.takeIf { it.isNotEmpty() }
                ?: state.planarBoundariesByFrame[frame]?.takeIf { it.isNotEmpty() }
                ?: state.planarDraftPoints
            val hasExistingTrackedOrKeyedSurface =
                state.planarBoundariesByFrame[frame]?.isNotEmpty() == true ||
                    currentPlanarKeyframeBoundary.isNotEmpty()
            if (existingBoundary.any { kotlin.math.hypot(it.x - point.x, it.y - point.y) < 6.0 }) return
            val updated = existingBoundary + point
            val historyGroup = "planar_polygon_add_${java.util.UUID.randomUUID()}"
            viewModel.setPlanarDraftPoints(updated, historyGroup)
            if (hasExistingTrackedOrKeyedSurface && updated.size >= 3) {
                viewModel.setPlanarBoundaryAtFrame(frame, updated, historyGroup)
                viewModel.addEditorKeyframe(
                    "planar-surface", "PLANAR_SURFACE",
                    updated.flatMap { listOf(it.x.toFloat(), it.y.toFloat()) },
                    "MANUAL"
                )
            }
            planarSurface = runCatching { PlanarSurface(updated) }.getOrNull()
        }
    }
    fun clearPlanarSelection(removeKeyframes: Boolean = false) {
        val historyGroup = "planar_clear_${java.util.UUID.randomUUID()}"
        viewModel.setPlanarDraftPoints(emptyList(), historyGroup)
        viewModel.setPlanarManualPoints(emptyList(), historyGroup)
        if (removeKeyframes) viewModel.removeEditorKeyframesForTargetType("PLANAR_SURFACE")
        planarSurface = null
        selectedPlanarManualPointIndex = -1
        viewModel.clearPlanarSurface()
    }
    fun movePlanarSelectionPoint(index: Int, x: Float, y: Float) {
        if (planarDragHistoryGroup.isBlank()) {
            planarDragHistoryGroup = "planar_boundary_drag_${java.util.UUID.randomUUID()}"
        }
        val bitmap = state.currentBitmap ?: return
        val trackingWidth = if (videoUri != null) (sourceWidth * viewModel.planarVideoTrackingScale).toInt().coerceAtLeast(1) else bitmap.width
        val trackingHeight = if (videoUri != null) (sourceHeight * viewModel.planarVideoTrackingScale).toInt().coerceAtLeast(1) else bitmap.height
        if (planarSelectionTool == "Manual Points") {
            // Manual seeds are stored separately from rectangle/polygon drafts.
            // Update the list actually rendered in Manual Points mode.
            val updated = viewModel.updatePlanarManualPoint(
                index = index,
                point = PlanarPoint(
                    x.toDouble().coerceIn(0.0, (trackingWidth - 1).toDouble()),
                    y.toDouble().coerceIn(0.0, (trackingHeight - 1).toDouble())
                ),
                frameIndex = state.playback.currentFrame,
                historyGroup = planarDragHistoryGroup
            ) ?: return
            planarDragEditedPoints = updated
            return
        }
        // Rectangle and polygon boundary editing retains its existing draft workflow.
        val points = currentPlanarKeyframeBoundary.takeIf { it.isNotEmpty() }
            ?: state.planarBoundariesByFrame[state.playback.currentFrame]?.takeIf { it.isNotEmpty() } ?: planarSurface?.boundary ?: state.planarDraftPoints
        if (index !in points.indices) return
        val updated = points.toMutableList()
        updated[index] = PlanarPoint(
            x.toDouble().coerceIn(0.0, (trackingWidth - 1).toDouble()),
            y.toDouble().coerceIn(0.0, (trackingHeight - 1).toDouble())
        )
        planarDragEditedPoints = updated
        if (state.planarBoundariesByFrame[state.playback.currentFrame]?.isNotEmpty() == true || currentPlanarKeyframeBoundary.isNotEmpty()) {
            viewModel.setPlanarBoundaryAtFrame(state.playback.currentFrame, updated, planarDragHistoryGroup)
        } else {
            viewModel.setPlanarDraftPoints(updated, planarDragHistoryGroup)
        }
        planarSurface = runCatching { PlanarSurface(updated) }.getOrNull()
    }
    fun scheduleMotionKeyframeInterval(pointId: String, frame: Int) {
        if (state.isMotionTracking) return
        val previousManualKey = state.editorKeyframes
            .filter {
                it.targetType == "MOTION_POINT" &&
                    it.targetId == pointId &&
                    it.frameIndex < frame &&
                    (it.source.equals("MANUAL", ignoreCase = true) || it.locked)
            }
            .maxByOrNull { it.frameIndex }
        if (previousManualKey != null && frame > previousManualKey.frameIndex) {
            val alreadyTracked = (previousManualKey.frameIndex + 1 until frame).any { sampleFrame ->
                state.motionObservationsByFrame[sampleFrame].orEmpty().any {
                    it.pointId == pointId && it.status == com.trackstudio.app.motion.model.MotionTrackStatus.TRACKED
                }
            }
            if (!alreadyTracked) {
                pendingMotionKeyframeInterval = pointId to (previousManualKey.frameIndex to frame)
            }
        }
    }

    fun schedulePlanarKeyframeInterval(frame: Int) {
        if (state.isPlanarTracking) return
        val previousManualKey = state.editorKeyframes
            .filter {
                it.targetType == "PLANAR_SURFACE" &&
                    it.targetId == "planar-surface" &&
                    it.frameIndex < frame &&
                    (it.source.equals("MANUAL", ignoreCase = true) || it.locked)
            }
            .maxByOrNull { it.frameIndex }
        if (previousManualKey != null && frame > previousManualKey.frameIndex) {
            val alreadyTracked = (previousManualKey.frameIndex + 1 until frame).any { sampleFrame ->
                state.planarBoundariesByFrame[sampleFrame].orEmpty().isNotEmpty()
            }
            if (!alreadyTracked) {
                pendingPlanarKeyframeInterval = previousManualKey.frameIndex to frame
            }
        }
    }

    fun finishPlanarPointMove() {
        val points = planarDragEditedPoints.ifEmpty { if (planarSelectionTool == "Manual Points") {
            currentPlanarManualSeedPoints
        } else {
            currentPlanarKeyframeBoundary.takeIf { it.isNotEmpty() }
                ?: state.planarBoundariesByFrame[state.playback.currentFrame]?.takeIf { it.isNotEmpty() } ?: state.planarDraftPoints
        } }
        if (points.isNotEmpty()) {
            viewModel.addEditorKeyframe(
                "planar-surface", "PLANAR_SURFACE",
                points.flatMap { listOf(it.x.toFloat(), it.y.toFloat()) },
                "MANUAL"
            )
            schedulePlanarKeyframeInterval(state.playback.currentFrame)
        }
        planarDragHistoryGroup = ""
        planarDragEditedPoints = emptyList()
    }
    fun selectPlanarSelectionTool(tool: String) {
        if (tool == planarSelectionTool) return
        // A new selection mode starts with a clean selection; stale surface
        // keyframes must not repopulate the previous mode's points.
        clearPlanarSelection(removeKeyframes = true)
        planarSelectionTool = tool
    }
    fun startPlanarTrackingFromCurrentFrame() {
        val frame = state.playback.currentFrame
        val frameBoundary = state.planarBoundariesByFrame[frame]?.takeIf { it.isNotEmpty() }
        val keyedBoundary = currentPlanarKeyframeBoundary.takeIf { it.isNotEmpty() }
        val mode = if (planarFeatureMode == "OpenCV + COLMAP SIFT") {
            PlanarTrackingMode.OPENCV_COLMAP_SIFT
        } else {
            PlanarTrackingMode.OPENCV
        }
        if (planarSelectionTool == "Manual Points") {
            val seeds = currentPlanarManualSeedPoints.distinct()
            if (seeds.size < 4) {
                viewModel.setPlanarTrackingError("Add at least four valid Circle Search points before starting planar tracking.")
                return
            }
            viewModel.startPlanarAutoTrack(null, mode, seeds, planarManualSearchRadiusPx)
        } else {
            val boundary = keyedBoundary?.takeIf { it.size >= 3 }
                ?: frameBoundary?.takeIf { it.size >= 3 }
                ?: planarSurface?.boundary
                ?: state.planarDraftPoints
            val surface = runCatching { PlanarSurface(boundary) }.getOrNull()
            if (surface == null) {
                viewModel.setPlanarTrackingError("Complete a valid planar selection on the current frame before tracking.")
            } else {
                viewModel.startPlanarAutoTrack(surface, mode)
            }
        }
    }

    fun finishPlanarPolygon() {
        if (planarSelectionTool == "Polygon" && state.planarDraftPoints.size >= 3) {
            planarSurface = runCatching { PlanarSurface(state.planarDraftPoints) }.getOrNull()
        }
    }
    val currentMotionObservations = run {
        val frame = state.playback.currentFrame
        val tracked = state.motionObservationsByFrame[frame].orEmpty()
            .filter { it.status == com.trackstudio.app.motion.model.MotionTrackStatus.TRACKED }
        val trackedIds = tracked.mapTo(mutableSetOf()) { it.pointId }
        val keyed = state.editorKeyframes
            .filter { it.targetType == "MOTION_POINT" && it.values.size >= 2 }
            .groupBy { it.targetId }
            .mapNotNull { (pointId, samples) ->
                if (pointId in trackedIds) return@mapNotNull null
                val ordered = samples.sortedBy { it.frameIndex }
                val before = ordered.lastOrNull { it.frameIndex <= frame }
                val after = ordered.firstOrNull { it.frameIndex >= frame }
                val exactManual = ordered.any {
                    it.frameIndex == frame &&
                        (it.source.equals("MANUAL", ignoreCase = true) || it.locked)
                }
                val bracketed = before != null && after != null && before.frameIndex != after.frameIndex
                val manualHold = before?.source.equals("MANUAL", ignoreCase = true) || before?.locked == true
                if (!exactManual && !bracketed && !manualHold) return@mapNotNull null
                val values = com.trackstudio.app.viewmodel.EditorKeyframeInterpolator
                    .interpolate(ordered, frame) ?: return@mapNotNull null
                com.trackstudio.app.motion.model.MotionTrackObservation(
                    pointId, frame, values[0], values[1],
                    minOf(before?.confidence ?: 1f, after?.confidence ?: 1f),
                    com.trackstudio.app.motion.model.MotionTrackStatus.TRACKED
                )
            }
        val resolved = tracked + keyed
        if (resolved.isNotEmpty()) resolved
        else if (state.motionStartFrame == frame) state.motionPoints.map { point ->
            com.trackstudio.app.motion.model.MotionTrackObservation(
                point.id, frame, point.x, point.y, 1f,
                com.trackstudio.app.motion.model.MotionTrackStatus.TRACKED
            )
        } else emptyList()
    }
    val previousMotionById = state.motionObservationsByFrame[(state.playback.currentFrame - 1).coerceAtLeast(0)]
        .orEmpty().associateBy { it.pointId }
    val motionPinAngles = currentMotionObservations.associate { observation ->
        observation.pointId to motionPinRotationDegrees
    }
    val motionProgressFrames = (state.motionTrackingProgress * state.playback.frameCount).toInt().coerceIn(0, state.playback.frameCount)
    // Cleanup remains usable on a single frame without a tracking pass. If no
    // correspondences exist, its stroke is held at the same image coordinates.
    val cleanupAvailable = true
    val useHardwareVideoPlayback = videoPlayer != null && cleanupBrushMode == "OFF" && cleanupStrokeRecords.isEmpty()
    val seekEditorFrame: (Int) -> Unit = { requestedFrame ->
        val safeFrame = requestedFrame.coerceIn(0, (state.playback.frameCount - 1).coerceAtLeast(0))
        val player = videoPlayer
        if (useHardwareVideoPlayback && player != null) {
            val resume = player.isPlaying
            player.seekTo(videoPositionForFrame(safeFrame))
            viewModel.seekTo(safeFrame)
            viewModel.syncExternalVideoPlayback(safeFrame, resume)
            if (resume) player.play()
        } else viewModel.seekTo(safeFrame)
    }
    val toggleEditorPlayback: () -> Unit = {
        val player = videoPlayer
        if (useHardwareVideoPlayback && player != null) {
            if (player.isPlaying) {
                val frame = frameAtVideoPosition(player.currentPosition)
                player.pause()
                viewModel.seekTo(frame)
            } else {
                viewModel.pause()
                val endFrame = if (state.playback.trimEndFrame >= 0) state.playback.trimEndFrame else state.playback.frameCount - 1
                val startFrame = state.playback.trimStartFrame.coerceIn(0, endFrame.coerceAtLeast(0))
                val startAt = if (state.playback.currentFrame >= endFrame) startFrame else state.playback.currentFrame
                player.seekTo(videoPositionForFrame(startAt))
                player.play()
                viewModel.syncExternalVideoPlayback(startAt, true)
            }
        } else viewModel.playPause()
    }
    // Playback frames can arrive faster than a brush render. A single serialized
    // renderer skips stale queued frames rather than cancelling useful work or running
    // multiple full-frame bitmap copies concurrently.
    LaunchedEffect(state.currentBitmap, state.playback.currentFrame, cleanupStrokeRecords, state.motionObservationsByFrame, state.planarBoundariesByFrame, state.editorKeyframes) {
        cleanupRenderJob?.cancel()
        cleanupRenderJob = null
        if (state.currentBitmap == null || cleanupStrokeRecords.isEmpty()) {
            cleanupFrames = emptyMap()
            return@LaunchedEffect
        }
        val targetFrame = state.playback.currentFrame
        val records = cleanupStrokeRecords
        val motionByFrame = state.motionObservationsByFrame
        val planarByFrame = state.planarBoundariesByFrame
        val editorKeyframes = state.editorKeyframes
        // Brush rendering is serialized and conflated by frame: stale queued frames
        // are skipped instead of spawning competing full-frame bitmap jobs. The frame
        // copy itself runs off the UI thread so playback decoding stays responsive.
        cleanupRenderJob = brushScope.launch {
            cleanupRenderMutex.withLock {
                val latestState = viewModel.uiState.value
                if (latestState.playback.currentFrame != targetFrame ||
                    latestCleanupStrokeRecords.value != records
                ) return@withLock
                val sourceBitmap = latestState.currentBitmap ?: return@withLock
                val sourceSnapshot = withContext(Dispatchers.Default) {
                    runCatching { sourceBitmap.copy(Bitmap.Config.ARGB_8888, true) }.getOrNull()
                } ?: return@withLock
                var retainedSnapshot = false
                try {
            val targetTrackingWidth = if (videoUri != null) (sourceWidth * videoProxyScale).toInt().coerceAtLeast(1) else sourceBitmap.width
            val targetTrackingHeight = if (videoUri != null) (sourceHeight * videoProxyScale).toInt().coerceAtLeast(1) else sourceBitmap.height
            val targetScaleX = sourceBitmap.width.toFloat() / targetTrackingWidth.coerceAtLeast(1)
            val targetScaleY = sourceBitmap.height.toFloat() / targetTrackingHeight.coerceAtLeast(1)
            val processed = withContext(Dispatchers.Default) {
                val output = sourceSnapshot
                records.forEach { record ->
                    currentCoroutineContext().ensureActive()
                    val transformed = if (record.frameIndex == targetFrame || record.referencePointIds.isEmpty() || record.referencePoints.isEmpty()) record.points else {
                        val currentPairs = if (record.trackingMode == "Motion Tracking") {
                            val observations = motionByFrame[targetFrame].orEmpty().associateBy { it.pointId }
                            record.referencePointIds.mapIndexedNotNull { index, id ->
                                if (index !in record.referencePoints.indices) return@mapIndexedNotNull null
                                val observation = observations[id]?.takeIf {
                                    it.status == com.trackstudio.app.motion.model.MotionTrackStatus.TRACKED
                                }
                                val keyedPosition = if (observation == null) {
                                    val samples = editorKeyframes.filter { it.targetType == "MOTION_POINT" && it.targetId == id }
                                    .sortedBy { it.frameIndex }
                                    val before = samples.lastOrNull { it.frameIndex <= targetFrame }
                                    val after = samples.firstOrNull { it.frameIndex >= targetFrame }
                                    val exactManual = samples.any {
                                        it.frameIndex == targetFrame &&
                                            (it.source.equals("MANUAL", ignoreCase = true) || it.locked)
                                    }
                                    val bracketed = before != null && after != null && before.frameIndex != after.frameIndex
                                    val manualHold = before?.source.equals("MANUAL", ignoreCase = true) || before?.locked == true
                                    if (exactManual || bracketed || manualHold) {
                                        com.trackstudio.app.viewmodel.EditorKeyframeInterpolator.interpolate(samples, targetFrame)
                                    } else null
                                } else null
                                val x = observation?.x?.toDouble() ?: keyedPosition?.getOrNull(0)?.toDouble()
                                val y = observation?.y?.toDouble() ?: keyedPosition?.getOrNull(1)?.toDouble()
                                if (x == null || y == null || !x.isFinite() || !y.isFinite()) null
                                else record.referencePoints[index] to PointF(x.toFloat() * targetScaleX, y.toFloat() * targetScaleY)
                            }
                        } else {
                            val trackedBoundary = planarByFrame[targetFrame].orEmpty()
                            val planarSamples = editorKeyframes.filter { it.targetType == "PLANAR_SURFACE" }
                                .groupBy { it.targetId }.values.flatten().sortedBy { it.frameIndex }
                            val keyedValues = com.trackstudio.app.viewmodel.EditorKeyframeInterpolator
                                .interpolate(planarSamples, targetFrame)
                            val keyedBoundary = keyedValues?.chunked(2)?.mapNotNull { pair ->
                                if (pair.size < 2) null else PlanarPoint(pair[0].toDouble(), pair[1].toDouble())
                            }.orEmpty()
                            val boundary = trackedBoundary.ifEmpty { keyedBoundary }
                            record.referencePointIds.mapNotNull { id ->
                                val index = id.toIntOrNull() ?: return@mapNotNull null
                                if (index !in record.referencePoints.indices || index !in boundary.indices) null
                                else record.referencePoints[index] to PointF(boundary[index].x.toFloat() * targetScaleX, boundary[index].y.toFloat() * targetScaleY)
                            }
                        }
                        // One motion point is sufficient for a translation-only brush follow;
                        // planar surface warps still require at least three correspondences.
                        val minimumMatches = if (record.trackingMode == "Motion Tracking") 1 else 3
                        if (currentPairs.size < minimumMatches) record.points else FootageCleanupBrush.transformPoints(
                            currentPairs.map { it.first }, currentPairs.map { it.second },
                            record.points, sourceBitmap.width, sourceBitmap.height
                        )
                    }
                    if (transformed.isNotEmpty()) {
                        FootageCleanupBrush.paintColorInPlace(output, transformed, record.radius, record.color)
                    }
                }
                output
            }
            // Ignore late results from an older brush edit; they must not overwrite
            // frames rendered with the latest stroke set.
            if (processed != null &&
                latestCleanupStrokeRecords.value == records &&
                viewModel.uiState.value.playback.currentFrame == targetFrame
            ) {
                // Keep only the currently displayed edited frame. Retaining a full
                // bitmap for every frame visited during playback caused heap growth.
                cleanupFrames = mapOf(targetFrame to processed)
                retainedSnapshot = true
            }
                } finally {
                    if (!retainedSnapshot && !sourceSnapshot.isRecycled) sourceSnapshot.recycle()
                }
            }
        }
    }

    LaunchedEffect(videoPlayer, isVideoPlayerPlaying, cleanupBrushMode) {
        val player = videoPlayer ?: return@LaunchedEffect
        if (cleanupBrushMode != "OFF" && player.isPlaying) {
            val frame = frameAtVideoPosition(player.currentPosition)
            player.pause()
            viewModel.seekTo(frame)
        }
    }

    LaunchedEffect(videoPlayer, isVideoPlayerPlaying, cleanupBrushMode, fps, videoFrameCount) {
        val player = videoPlayer ?: return@LaunchedEffect
        if (cleanupBrushMode == "OFF" && isVideoPlayerPlaying) {
            while (isActive && player.isPlaying) {
                val frame = frameAtVideoPosition(player.currentPosition)
                viewModel.syncExternalVideoPlayback(frame, true)
                delay(24)
            }
        }
    }

    val activeTrackingProgress = if (state.isMotionTracking) CameraTrackingProgress(
        motionProgressFrames, state.playback.frameCount, "Motion tracking",
        state.motionTrackingProgress, motionProgressFrames, state.playback.frameCount
    ) else if (state.isPlanarTracking) CameraTrackingProgress(
        (state.planarTrackingProgress * state.playback.frameCount).toInt(), state.playback.frameCount,
        "Planar tracking", state.planarTrackingProgress,
        (state.planarTrackingProgress * state.playback.frameCount).toInt(), state.playback.frameCount
    ) else state.trackingProgress

    BoxWithConstraints(
        modifier = Modifier
            .fillMaxSize()
            .background(PanelBackground)
    ) {
        val windowWidth = maxWidth
        val windowHeight = maxHeight
        val compactHeight = windowHeight < 460.dp
        val inlinePanel = true // Screenshot-matched portrait editor uses a docked inspector.
        // Keep the inspector useful without taking space away from the footage.
        val panelWidth = (windowWidth * 0.23f).coerceIn(196.dp, 320.dp)
        val playbackHeight = (windowHeight * 0.22f).coerceIn(100.dp, 190.dp)
        val drawerWidth = minOf(320.dp, windowWidth * 0.88f)
        val gap = if (compactHeight) 8.dp else 12.dp

        BackHandler {
            when {
                showReconstructionViewport -> showReconstructionViewport = false
                panelOpen && !inlinePanel -> panelOpen = false
                fullscreen -> fullscreen = false
                else -> onBack()
            }
        }

        Column(Modifier.fillMaxSize()) {
            if (!fullscreen) {
                Row(
                    modifier = Modifier.fillMaxWidth().background(PanelBackground)
                        .padding(horizontal = 16.dp, vertical = 10.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    Text("⬡", color = AccentPrimary, fontSize = 29.sp, fontWeight = androidx.compose.ui.text.font.FontWeight.Bold)
                    Row(Modifier.weight(1f), verticalAlignment = Alignment.CenterVertically) {
                        Text("Track", color = TextPrimary, fontSize = 20.sp, fontWeight = androidx.compose.ui.text.font.FontWeight.Bold)
                        Text("Studio", color = AccentPrimary, fontSize = 20.sp, fontWeight = androidx.compose.ui.text.font.FontWeight.Bold)
                    }
                    Box {
                        Row(
                            Modifier.clip(RoundedCornerShape(24.dp)).background(Color(0xFF151C2C))
                                .border(BorderStroke(1.dp, PanelBorder), RoundedCornerShape(24.dp))
                                .clickable { headerMenuOpen = true }
                                .padding(horizontal = 12.dp, vertical = 10.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(projectName.ifBlank { "Untitled Project" }, color = TextPrimary, fontSize = 12.sp, maxLines = 1)
                            Text("⌄", color = TextSecondary, modifier = Modifier.padding(start = 6.dp))
                        }
                        androidx.compose.material3.DropdownMenu(expanded = headerMenuOpen, onDismissRequest = { headerMenuOpen = false }) {
                            androidx.compose.material3.DropdownMenuItem(
                                text = { Text("Save project") },
                                onClick = { headerMenuOpen = false; viewModel.saveEditorTrackingResults() }
                            )
                            androidx.compose.material3.DropdownMenuItem(
                                text = { Text("Close editor") },
                                onClick = { headerMenuOpen = false; onBack() }
                            )
                        }
                    }
                    Text(
                        "▣", color = AccentPrimary, fontSize = 23.sp,
                        modifier = Modifier.clip(RoundedCornerShape(12.dp)).background(Color(0xFF151C2C))
                            .clickable { viewModel.saveEditorTrackingResults() }.padding(horizontal = 10.dp, vertical = 7.dp)
                    )
                    Text("⋮", color = TextPrimary, fontSize = 24.sp,
                        modifier = Modifier.clickable { headerMenuOpen = true }.padding(horizontal = 3.dp))
                }
            }
            Box(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth()
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxSize()
                        .padding(
                            horizontal = if (fullscreen) 0.dp else gap,
                            vertical = if (fullscreen) 0.dp else gap
                        ),
                    verticalArrangement = Arrangement.spacedBy(gap)
                ) {
                    Column(
                        modifier = Modifier
                            .weight(if (fullscreen) 1f else 0.66f)
                            .fillMaxWidth()
                    ) {
                        Box(Modifier.weight(1f).fillMaxWidth()) {
                        ViewerPanel(
                            bitmap = cleanupFrames[state.playback.currentFrame] ?: state.currentBitmap,
                            videoPlayer = videoPlayer,
                            renderVideoSurface = useHardwareVideoPlayback && isVideoPlayerPlaying,
                            trackingPoints = if (selectedTrackingMode == "3D Cam Track" && showTrackPointsOverlay) state.trackingPointsByFrame[state.playback.currentFrame].orEmpty() else emptyList(),
                            anchorSegments = if (selectedTrackingMode == "3D Cam Track" && (showAnchorOverlay || (showAnchorPin && trackingMarkerStyle == "LOGO"))) state.anchorSegmentsByFrame[state.playback.currentFrame].orEmpty() else emptyList(),
                            showAnchorAxes = false,
                            showPlaneGrid = showPlaneGrid,
                            showTestObject = showTestObject,
                            cameraPose = if (selectedTrackingMode == "3D Cam Track" && state.cameraSolveAvailable) {
                                state.cameraPoses.firstOrNull { it.frameIndex == state.playback.currentFrame }
                                    ?.takeIf { it.status != com.trackstudio.app.tracking.CameraPoseStatus.UNREGISTERED }
                                    ?: state.cameraPoses.asSequence()
                                        .filter { it.status != com.trackstudio.app.tracking.CameraPoseStatus.UNREGISTERED }
                                        .minByOrNull { kotlin.math.abs(it.frameIndex - state.playback.currentFrame) }
                                        ?.takeIf { kotlin.math.abs(it.frameIndex - state.playback.currentFrame) <= 1 }
                            } else null,
                            cameraIntrinsics = state.cameraIntrinsics,
                            cameraLandmarks = state.cameraLandmarks,
                            testObjectTranslationX = testObjectTranslationX,
                            testObjectTranslationY = testObjectTranslationY,
                            testObjectTranslationZ = testObjectTranslationZ,
                            testObjectScale = testObjectScale,
                            testObjectRotationX = testObjectRotationX,
                            testObjectRotationY = testObjectRotationY,
                            testObjectRotationZ = testObjectRotationZ,
                            showAnchorPin = showAnchorPin && if (trackingMarkerStyle == "LOGO") {
                                !state.isMotionTracking && !state.isPlanarTracking && !state.isAutoTracking &&
                                    ((selectedTrackingMode == "3D Cam Track" && state.cameraSolveAvailable) ||
                                     (selectedTrackingMode == "Planar Tracker" && state.planarTrackingProgress >= 1f) ||
                                     (selectedTrackingMode == "Motion Tracking" && state.motionTrackingProgress >= 1f))
                            } else {
                                !state.isMotionTracking && !state.isPlanarTracking && !state.isAutoTracking
                            },
                            trackingMarkerStyle = trackingMarkerStyle,
                            logoRotationX = logoRotationX,
                            logoRotationY = logoRotationY,
                            logoRotationZ = logoRotationZ,
                            motionObservations = if (selectedTrackingMode == "Motion Tracking") currentMotionObservations else emptyList(),
                            motionPoints = state.motionPoints,
                            motionPinAngles = motionPinAngles,
                            selectedMotionPointId = if (selectedTrackingMode == "Motion Tracking") selectedMotionPointId else null,
                            selectedMotionSearchRadiusPx = state.motionPoints.firstOrNull { it.id == selectedMotionPointId }?.searchRadiusPx ?: 36f,
                            onMotionSearchRadiusChanged = { radius ->
                                selectedMotionPointId?.let { viewModel.setMotionPointSearchRadius(it, radius) }
                            },
                            onMotionPointSelected = { selectedMotionPointId = it },
                            onMotionPointMoved = viewModel::moveMotionPoint,
                            onDeleteSelectedMotionPoint = {
                                selectedMotionPointId?.let(viewModel::removeMotionPoint)
                                selectedMotionPointId = null
                            },
                            onRetrackSelectedMotionPoint = {
                                selectedMotionPointId?.let { id ->
                                    viewModel.startMotionAutoTrack(useColmapRecovery = colmapRecoveryEnabled, pointId = id)
                                }
                            },
                            onImageCoordinateTap = if (selectedTrackingMode == "Motion Tracking" && cleanupBrushMode == "OFF") { x, y -> viewModel.addMotionPoint(x, y, motionSearchMode, motionSearchRadiusPx) } else null,
                            onPlanarCoordinateTap = if (selectedTrackingMode == "Planar Tracker" && !state.isPlanarTracking && cleanupBrushMode == "OFF") ::addPlanarSelectionPoint else null,
                            pointPlacementEnabled = pointInteractionMode == "ADD",
                            // Add mode only places points on empty footage. Select mode
                            // owns selection and dragging, so a correction cannot also
                            // be interpreted as a point-placement gesture.
                            onPlanarPointMoveStarted = if (selectedTrackingMode == "Planar Tracker" && pointInteractionMode == "SELECT" && !state.isPlanarTracking && cleanupBrushMode == "OFF") {
                                { planarDragHistoryGroup = "planar_boundary_drag_${java.util.UUID.randomUUID()}"; planarDragEditedPoints = emptyList() }
                            } else null,
                            onPlanarPointMoved = if (selectedTrackingMode == "Planar Tracker" && pointInteractionMode == "SELECT" && !state.isPlanarTracking && cleanupBrushMode == "OFF") { index, x, y -> movePlanarSelectionPoint(index, x, y) } else null,
                            onPlanarPointMoveFinished = if (selectedTrackingMode == "Planar Tracker" && pointInteractionMode == "SELECT" && !state.isPlanarTracking && cleanupBrushMode == "OFF") ::finishPlanarPointMove else null,
                            onPlanarPointSelected = if (selectedTrackingMode == "Planar Tracker" && pointInteractionMode == "SELECT" && !state.isPlanarTracking && cleanupBrushMode == "OFF") { kind, index -> selectedPlanarPointKind = kind; selectedPlanarManualPointIndex = index } else null,
                            selectedPlanarPointIndex = if (selectedTrackingMode == "Planar Tracker") selectedPlanarManualPointIndex else -1,
                            selectedPlanarPointKind = selectedPlanarPointKind,
                            isPlanarTrackerView = selectedTrackingMode == "Planar Tracker",
                            onDeleteSelectedPlanarPoint = {
                                if (selectedPlanarManualPointIndex >= 0) viewModel.removePlanarPoint(selectedPlanarManualPointIndex, selectedPlanarPointKind)
                                selectedPlanarManualPointIndex = -1
                            },
                            planarBoundary = if (selectedTrackingMode == "Planar Tracker") {
                                if (planarSelectionTool == "Manual Points") {
                                    // Use current-frame Circle Search observations for match-move; original seeds are fallback only.
                                    state.planarBoundariesByFrame[state.playback.currentFrame]?.takeIf { it.size >= 4 }
                                        ?: currentPlanarManualSeedPoints
                                } else currentPlanarKeyframeBoundary.takeIf { it.size >= 3 }
                                    ?: state.planarBoundariesByFrame[state.playback.currentFrame]?.takeIf { it.size >= 3 }
                                    ?: planarSurface?.boundary ?: state.planarDraftPoints
                                } else emptyList(),
                            planarReferenceBoundary = if (selectedTrackingMode == "Planar Tracker") {
                                // The current tracked points are the destination, not the
                                // reference plane. Keep the first manual seed/keyframe fixed
                                // so the logo homography captures the surface's actual motion.
                                com.trackstudio.app.viewmodel.PlanarTrackReferenceResolver.resolve(
                                    frameIndex = state.playback.currentFrame,
                                    frameBoundaries = state.planarBoundariesByFrame,
                                    keyframes = state.editorKeyframes,
                                    fallback = if (planarSelectionTool == "Manual Points") {
                                        state.planarManualPoints
                                    } else {
                                        planarSurface?.boundary ?: state.planarDraftPoints
                                    }
                                )
                            } else emptyList(),
                            connectPlanarBoundary = (planarSelectionTool == "Rectangle" || planarSelectionTool == "Polygon") &&
                                state.planarManualPoints.isEmpty(),
                            planeGridTranslationX = planeGridTranslationX,
                            planeGridTranslationY = planeGridTranslationY,
                            planeGridTranslationZ = planeGridTranslationZ,
                            planeGridScale = planeGridScale,
planeGridRotationX = planeGridRotationX,
                            planeGridRotationY = planeGridRotationY,
                            planeGridRotationZ = planeGridRotationZ,
                            planarManualPoints = if (selectedTrackingMode == "Planar Tracker" && planarSelectionTool == "Manual Points") {
                                currentPlanarManualSeedPoints
                            } else emptyList(),
                            planarManualSearchRadiusPx = planarManualSearchRadiusPx,
                            onPlanarManualSearchRadiusChanged = { radius -> val safe = radius.coerceIn(12f, 240f); viewModel.updateOverlaySettings("planar_search_radius") { s -> s.copy(planarManualSearchRadiusPx = safe) }; planarManualSearchRadiusPx = safe },
                            allowPointEditing = selectedTrackingMode == "Motion Tracking" && cleanupBrushMode == "OFF" && !(state.isMotionTracking || state.isAutoTracking || state.isPlanarTracking),
                            // Video observations are measured in the smaller tracking
                            // proxy and projected onto the clearer viewer proxy.
                            trackingCoordinateWidth = if (selectedTrackingMode == "Planar Tracker" && videoUri != null) {
                                (sourceWidth * viewModel.planarVideoTrackingScale).toInt().coerceAtLeast(1)
                            } else if (selectedTrackingMode == "Motion Tracking" && videoUri != null) {
                                (sourceWidth * videoProxyScale).toInt().coerceAtLeast(1)
                            } else if (selectedTrackingMode == "3D Cam Track") {
                                if (videoUri != null) (sourceWidth * viewModel.cameraVideoTrackingScale).toInt().coerceAtLeast(1)
                                else (state.currentBitmap?.width ?: sourceWidth)
                            } else 0,
                            trackingCoordinateHeight = if (selectedTrackingMode == "Planar Tracker" && videoUri != null) {
                                (sourceHeight * viewModel.planarVideoTrackingScale).toInt().coerceAtLeast(1)
                            } else if (selectedTrackingMode == "Motion Tracking" && videoUri != null) {
                                (sourceHeight * videoProxyScale).toInt().coerceAtLeast(1)
                            } else if (selectedTrackingMode == "3D Cam Track") {
                                if (videoUri != null) (sourceHeight * viewModel.cameraVideoTrackingScale).toInt().coerceAtLeast(1)
                                else (state.currentBitmap?.height ?: sourceHeight)
                            } else 0,
                            showTrackPointsOverlay = showTrackPointsOverlay,
                            showMotionPlanarPoints = showMotionPlanarPoints,
                            cleanupBrushActive = cleanupBrushMode != "OFF",
                            onCleanupStroke = { stroke ->
                                val frameIndex = state.playback.currentFrame
                                val base = cleanupFrames[frameIndex] ?: state.currentBitmap
                                if (base != null && stroke.isNotEmpty()) {
                                    val points = stroke.map { PointF(it.x, it.y) }
                                    when (cleanupBrushMode) {
                                        "SELECT" -> {
                                            val sampled = FootageCleanupBrush.sampleColor(state.currentBitmap ?: base, points.first())
                                            cleanupBrushColorArgb = sampled
                                            if (sampled !in cleanupBrushColors) cleanupBrushColors = cleanupBrushColors + sampled
                                        }
                                        "PAINT" -> {
                                            val paintColor = cleanupBrushColorArgb
                                            val brushRadius = cleanupBrushRadiusPx
                                            val trackingWidth = if (videoUri != null) (sourceWidth * videoProxyScale).toInt().coerceAtLeast(1) else base.width
                                            val trackingHeight = if (videoUri != null) (sourceHeight * videoProxyScale).toInt().coerceAtLeast(1) else base.height
                                            val scaleX = base.width.toFloat() / trackingWidth.coerceAtLeast(1)
                                            val scaleY = base.height.toFloat() / trackingHeight.coerceAtLeast(1)
                                            val motionRefs = state.motionObservationsByFrame[frameIndex].orEmpty()
                                            val referenceIds: List<String>
                                            val referencePoints: List<PointF>
                                            if (selectedTrackingMode == "Motion Tracking") {
                                                val observations = motionRefs.filter { it.x.isFinite() && it.y.isFinite() }
                                                if (observations.isNotEmpty()) {
                                                    referenceIds = observations.map { it.pointId }
                                                    referencePoints = observations.map { PointF(it.x * scaleX, it.y * scaleY) }
                                                } else {
                                                    referenceIds = state.motionPoints.map { it.id }
                                                    referencePoints = state.motionPoints.map { PointF(it.x * scaleX, it.y * scaleY) }
                                                }
                                            } else {
                                                val boundary = currentPlanarKeyframeBoundary.takeIf { it.isNotEmpty() }
                                                    ?: state.planarBoundariesByFrame[frameIndex]?.takeIf { it.isNotEmpty() }
                                                    ?: if (planarSelectionTool == "Manual Points") state.planarManualPoints else state.planarDraftPoints
                                                referenceIds = boundary.indices.map { it.toString() }
                                                referencePoints = boundary.map { PointF(it.x.toFloat() * scaleX, it.y.toFloat() * scaleY) }
                                            }
                                            cleanupStrokeRecords = cleanupStrokeRecords + TrackedCleanupStroke(
                                                frameIndex, points.toList(), brushRadius, paintColor,
                                                selectedTrackingMode, referenceIds, referencePoints
                                            )
                                             cleanupFrames = emptyMap()
                                        }
                                        "CLONE" -> {
                                            val source = cleanupCloneSource
                                            if (source == null) {
                                                cleanupCloneSource = stroke.first()
                                                cleanupCloneSnapshot = base.copy(Bitmap.Config.ARGB_8888, false)
                                            } else {
                                                val snapshot = cleanupCloneSnapshot ?: base
                                                val edited = FootageCleanupBrush.cloneTexture(base, snapshot, points, PointF(source.x, source.y), cleanupBrushRadiusPx)
                                                cleanupFrames = cleanupFrames + (frameIndex to edited)
                                            }
                                        }
                                    }
                                }
                            },
                            markerColorArgb = markerColorArgb,
                            markerSizeDp = markerSizeDp,
                            markerOutline = markerOutline,
                            markerOpacity = markerOpacity,
                            anchorLineWidthDp = anchorLineWidthDp,
                            isLoading = state.isLoadingFrame,
                            errorMessage = state.errorMessage,
                            zoom = zoom,
                            onZoomChanged = { zoom = it },
                            compact = compactHeight,
                            fullscreen = fullscreen,
                            onToggleFullscreen = { fullscreen = !fullscreen },
                            modifier = Modifier.fillMaxSize()
                        )
                        ReconstructionViewport(
                            visible = showReconstructionViewport,
                            poses = state.cameraPoses,
                            landmarks = state.cameraLandmarks,
                            currentFrame = state.playback.currentFrame,
                            onDismiss = { showReconstructionViewport = false },
                            modifier = Modifier.fillMaxSize()
                        )
                        }

                        PlaybackPanel(
                            state = state,
                            poster = timelinePoster ?: state.currentBitmap,
                            compact = compactHeight,
                            isFullscreen = fullscreen,
                            panelHeight = playbackHeight,
                            onToggleFullscreen = { fullscreen = !fullscreen },
                            onPlayPause = toggleEditorPlayback,
                            onFirstFrame = { seekEditorFrame(state.playback.trimStartFrame) },
                            onLastFrame = { seekEditorFrame(if (state.playback.trimEndFrame >= 0) state.playback.trimEndFrame else state.playback.frameCount - 1) },
                            onPreviousFrame = { seekEditorFrame(state.playback.currentFrame - 1) },
                            onNextFrame = { seekEditorFrame(state.playback.currentFrame + 1) },
                            onSeek = seekEditorFrame,
                            onSpeedChanged = { speed -> viewModel.setPlaybackSpeed(speed); videoPlayer?.setPlaybackSpeed(speed.toFloat()) },
                            onUndo = viewModel::undo,
                            onRedo = viewModel::redo,
                            onTrimStartChanged = viewModel::setTimelineTrimStart,
                            onTrimEndChanged = viewModel::setTimelineTrimEnd,
                            onResetTrim = viewModel::resetTimelineTrim,
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(bottom = if (fullscreen) 0.dp else gap)
                        )
                    }

                    if (inlinePanel && panelOpen && !fullscreen) {
                        WorkspaceRightPanel(
                            projectName = projectName,
                            activeSection = selectedBottomTab,
                            fps = state.playback.fps,
                            frameCount = state.playback.frameCount,
                            isAutoTracking = state.isAutoTracking || state.isMotionTracking || (state.isPlanarTracking && !planarKeyframeRecoveryActive),
                            isTrackingBusy = state.isAutoTracking || state.isMotionTracking || state.isPlanarTracking,
                            isTrackingPaused = state.isTrackingPaused,
                            trackingProgress = activeTrackingProgress,
                            trackingError = when (selectedTrackingMode) { "Motion Tracking" -> state.motionTrackingError; "Planar Tracker" -> state.planarTrackingError; else -> state.trackingError },
                            trackingSummary = state.trackingSummary,
                            hasCameraSolve = state.cameraSolveAvailable,
                            trackingExportMessage = state.trackingExportMessage,
                            onExportCameraSolve = exportCameraSolve,
                            onAutoTrack = {
                                when (selectedTrackingMode) {
                                    "Motion Tracking" -> viewModel.startMotionAutoTrack(
                                        useColmapRecovery = colmapRecoveryEnabled,
                                        endFrameInclusive = motionTrackEndFrame
                                    )
                                    "3D Cam Track" -> viewModel.startAutoTrack()
                                    "Planar Tracker" -> startPlanarTrackingFromCurrentFrame()
                                }
                            },
                            selectedTrackingMode = selectedTrackingMode,
                            onTrackingModeSelected = {
                                selectedTrackingMode = it
                                pointInteractionMode = "SELECT"
                                selectedMotionPointId = null
                                selectedPlanarManualPointIndex = -1
                            },
                            motionPointCount = state.motionPoints.size,
                            currentFrame = state.playback.currentFrame,
                            motionTrackEndFrame = motionTrackEndFrame,
                            onMotionTrackEndFrameChanged = { motionTrackEndFrame = it },
                            useColmapRecovery = colmapRecoveryEnabled,
                            onColmapRecoveryChanged = { colmapRecoveryEnabled = it },
                            onClearMotionPoints = viewModel::clearMotionPoints,
                            pointInteractionMode = pointInteractionMode,
                            onPointInteractionModeChanged = { mode ->
                                // Add/Select controls only the interaction mode. The
                                // Planar search method remains exactly as chosen in Tools.
                                pointInteractionMode = mode
                            },
                            selectedMotionPointId = selectedMotionPointId,
                            onDeleteSelectedMotionPoint = {
                                selectedMotionPointId?.let(viewModel::removeMotionPoint)
                                selectedMotionPointId = null
                            },
                            motionSearchRadiusPx = state.motionPoints.firstOrNull { it.id == selectedMotionPointId }?.searchRadiusPx ?: motionSearchRadiusPx,
                            onMotionSearchRadiusChanged = { radius ->
                                motionSearchRadiusPx = radius
                                selectedMotionPointId?.let { viewModel.setMotionPointSearchRadius(it, radius) }
                            },
                            selectedPlanarPointKind = selectedPlanarPointKind,
                            planarManualSearchRadiusPx = planarManualSearchRadiusPx,
                            onPlanarManualSearchRadiusChanged = { planarManualSearchRadiusPx = it.coerceIn(12f, 240f) },
                            cleanupAvailable = cleanupAvailable,
                            cleanupBrushMode = cleanupBrushMode,
                            cleanupBrushColorArgb = cleanupBrushColorArgb,
                            cleanupBrushRadiusPx = cleanupBrushRadiusPx,
                            onCleanupBrushModeChanged = { mode ->
                                cleanupBrushMode = mode
                                if (mode == "OFF") {
                                    cleanupCloneSource = null
                                    cleanupCloneSnapshot = null
                                    cleanupBrushColors = emptyList()
                                    cleanupBrushColorArgb = 0xFFFF5252.toInt()
                                }
                            },
                            cleanupBrushColors = cleanupBrushColors,
                            onCleanupBrushColorChanged = {
                                cleanupBrushColorArgb = it
                                if (it !in cleanupBrushColors) cleanupBrushColors = cleanupBrushColors + it
                            },
                            onCleanupBrushRadiusChanged = { val radius = it.coerceIn(4f, 90f); viewModel.updateOverlaySettings("cleanup_radius") { s -> s.copy(cleanupBrushRadiusPx = radius) }; cleanupBrushRadiusPx = radius },
                            onResetCleanupCloneSource = { cleanupCloneSource = null; cleanupCloneSnapshot = null },
                            selectedPlanarManualPointIndex = selectedPlanarManualPointIndex,
                            onDeleteSelectedPlanarPoint = {
                                if (selectedPlanarManualPointIndex >= 0) {
                                    viewModel.removePlanarPoint(selectedPlanarManualPointIndex, selectedPlanarPointKind)
                                }
                                selectedPlanarManualPointIndex = -1
                            },
                            manualTrackingActive = manualTrackingActive,
                            keyframeCount = state.editorKeyframes.size,
                            keyframes = state.editorKeyframes,
                            onDeleteKeyframe = viewModel::removeEditorKeyframe,
                            onToggleKeyframeLock = { keyframe -> viewModel.setEditorKeyframeLocked(keyframe.id, !keyframe.locked) },
                            onManualTrackingSelected = {
                            manualTrackingActive = true
                            selectedTrackingMode = "Motion Tracking"
                            activeToolPopup = null
                            },
                            onExitManualTracking = { manualTrackingActive = false },
                            onAddKeyframe = {
                            val frame = state.playback.currentFrame
                            when (selectedTrackingMode) {
                            "Motion Tracking" -> {
                            val point = state.motionPoints.firstOrNull { it.id == selectedMotionPointId } ?: state.motionPoints.lastOrNull()
                            val observation = point?.let { selected -> state.motionObservationsByFrame[frame].orEmpty().firstOrNull { it.pointId == selected.id } }
                            if (point != null) {
                                val usableObservation = observation?.takeIf {
                                    it.status != com.trackstudio.app.motion.model.MotionTrackStatus.LOST
                                }
                                viewModel.addEditorKeyframe(
                                    point.id, "MOTION_POINT",
                                    listOf(usableObservation?.x ?: point.x, usableObservation?.y ?: point.y),
                                    "MANUAL"
                                )
                                scheduleMotionKeyframeInterval(point.id, frame)
                            }
                            }
                            "Planar Tracker" -> {
                            val points = if (planarSelectionTool == "Manual Points") currentPlanarManualSeedPoints
                                else currentPlanarKeyframeBoundary.takeIf { it.isNotEmpty() }
                                    ?: state.planarBoundariesByFrame[frame]?.takeIf { it.isNotEmpty() }
                                    ?: state.planarDraftPoints
                            if (points.isNotEmpty()) {
                                viewModel.addEditorKeyframe("planar-surface", "PLANAR_SURFACE", points.flatMap { listOf(it.x.toFloat(), it.y.toFloat()) }, "MANUAL")
                                schedulePlanarKeyframeInterval(frame)
                            }
                            }
                            }
                            },
                            planarSelectionTool = planarSelectionTool,
                            onPlanarSelectionToolChanged = ::selectPlanarSelectionTool,
                            planarFeatureMode = planarFeatureMode,
                            onPlanarFeatureModeChanged = { planarFeatureMode = it },
                            planarPointCount = if (planarSelectionTool == "Manual Points") {
                                (currentPlanarManualSeedPoints).size
                            } else planarSurface?.boundary?.size ?: state.planarDraftPoints.size,
                            onPlanarFinishPolygon = ::finishPlanarPolygon,
                            onPlanarClearSurface = { clearPlanarSelection(removeKeyframes = true) },
                            onCancelAutoTrack = { viewModel.cancelAutoTrack(); viewModel.cancelMotionAutoTrack(); viewModel.cancelPlanarAutoTrack() },
                            onToggleTrackingPause = { if (state.isTrackingPaused) viewModel.resumeAutoTrack() else viewModel.pauseAutoTrack() },
                            onOpen3DTest = { activeToolPopup = "Test Object" },
                            onOpenTrackerTools = { activeToolPopup = "Tracker Settings" },
                            onOpenToolSettings = { tool -> selectedTrackingMode = when (tool) {
                                "3D Cam Tracker" -> "3D Cam Track"
                                "Motion Tracker" -> "Motion Tracking"
                                else -> "Planar Tracker"
                            }; activeToolPopup = tool },
                            onOpenReconstruction = { showReconstructionViewport = !showReconstructionViewport },
                        isReconstructionOpen = showReconstructionViewport,
                            modifier = Modifier
                                .fillMaxWidth()
                                .weight(0.34f)
                        )
                    }
                }

                if (panelOpen && !inlinePanel && !fullscreen) {
                    Box(
                        modifier = Modifier
                            .fillMaxSize()
                            .background(Color(0x99000000))
                            .pointerInput(Unit) {
                                detectTapGestures { panelOpen = false }
                            }
                    )

                    WorkspaceRightPanel(
                        projectName = projectName,
                        fps = state.playback.fps,
                        frameCount = state.playback.frameCount,
                        isAutoTracking = state.isAutoTracking || state.isMotionTracking || (state.isPlanarTracking && !planarKeyframeRecoveryActive),
                        isTrackingBusy = state.isAutoTracking || state.isMotionTracking || state.isPlanarTracking,
                        isTrackingPaused = state.isTrackingPaused,
                        trackingProgress = activeTrackingProgress,
                        trackingError = when (selectedTrackingMode) { "Motion Tracking" -> state.motionTrackingError; "Planar Tracker" -> state.planarTrackingError; else -> state.trackingError },
                        trackingSummary = state.trackingSummary,
                        hasCameraSolve = state.cameraSolveAvailable,
                        trackingExportMessage = state.trackingExportMessage,
                        onExportCameraSolve = exportCameraSolve,
                        onAutoTrack = { when (selectedTrackingMode) {
                            "Motion Tracking" -> viewModel.startMotionAutoTrack(
                                useColmapRecovery = colmapRecoveryEnabled,
                                endFrameInclusive = motionTrackEndFrame
                            )
                            "3D Cam Track" -> viewModel.startAutoTrack()
                            "Planar Tracker" -> startPlanarTrackingFromCurrentFrame()
                        } },
                        selectedTrackingMode = selectedTrackingMode,
                        onTrackingModeSelected = {
                                selectedTrackingMode = it
                                pointInteractionMode = "SELECT"
                                selectedMotionPointId = null
                                selectedPlanarManualPointIndex = -1
                            },
                        motionPointCount = state.motionPoints.size,
                        currentFrame = state.playback.currentFrame,
                        motionTrackEndFrame = motionTrackEndFrame,
                        onMotionTrackEndFrameChanged = { motionTrackEndFrame = it },
                        useColmapRecovery = colmapRecoveryEnabled,
                        onColmapRecoveryChanged = { colmapRecoveryEnabled = it },
                        onClearMotionPoints = viewModel::clearMotionPoints,
                            pointInteractionMode = pointInteractionMode,
                            onPointInteractionModeChanged = { mode ->
                                // Add/Select controls only the interaction mode. The
                                // Planar search method remains exactly as chosen in Tools.
                                pointInteractionMode = mode
                            },
                            selectedMotionPointId = selectedMotionPointId,
                            onDeleteSelectedMotionPoint = {
                                selectedMotionPointId?.let(viewModel::removeMotionPoint)
                                selectedMotionPointId = null
                            },
                            motionSearchRadiusPx = state.motionPoints.firstOrNull { it.id == selectedMotionPointId }?.searchRadiusPx ?: motionSearchRadiusPx,
                            onMotionSearchRadiusChanged = { radius ->
                                motionSearchRadiusPx = radius
                                selectedMotionPointId?.let { viewModel.setMotionPointSearchRadius(it, radius) }
                            },
                            selectedPlanarPointKind = selectedPlanarPointKind,
                            planarManualSearchRadiusPx = planarManualSearchRadiusPx,
                            onPlanarManualSearchRadiusChanged = { planarManualSearchRadiusPx = it.coerceIn(12f, 240f) },
                        manualTrackingActive = manualTrackingActive,
                        keyframeCount = state.editorKeyframes.size,
                        onManualTrackingSelected = {
                        manualTrackingActive = true
                        selectedTrackingMode = "Motion Tracking"
                        activeToolPopup = null
                        },
                        onAddKeyframe = {
                        val frame = state.playback.currentFrame
                        when (selectedTrackingMode) {
                        "Motion Tracking" -> {
                        val point = state.motionPoints.firstOrNull { it.id == selectedMotionPointId } ?: state.motionPoints.lastOrNull()
                        val observation = point?.let { selected -> state.motionObservationsByFrame[frame].orEmpty().firstOrNull { it.pointId == selected.id } }
                        if (point != null && observation?.status != com.trackstudio.app.motion.model.MotionTrackStatus.LOST) {
                                viewModel.addEditorKeyframe(point.id, "MOTION_POINT", listOf(observation?.x ?: point.x, observation?.y ?: point.y), "MANUAL")
                            }
                        }
                        "Planar Tracker" -> {
                        val points = currentPlanarKeyframeBoundary.takeIf { it.isNotEmpty() }
                                ?: state.planarBoundariesByFrame[frame]?.takeIf { it.isNotEmpty() }
                                ?: if (planarSelectionTool == "Manual Points") state.planarManualPoints else state.planarDraftPoints
                        if (points.isNotEmpty()) viewModel.addEditorKeyframe("planar-surface", "PLANAR_SURFACE", points.flatMap { listOf(it.x.toFloat(), it.y.toFloat()) }, "MANUAL")
                        }
                        }
                        },
                        planarSelectionTool = planarSelectionTool,
                        onPlanarSelectionToolChanged = ::selectPlanarSelectionTool,
                        planarFeatureMode = planarFeatureMode,
                        onPlanarFeatureModeChanged = { planarFeatureMode = it },
                        planarPointCount = if (planarSelectionTool == "Manual Points") {
                                (currentPlanarManualSeedPoints).size
                            } else planarSurface?.boundary?.size ?: state.planarDraftPoints.size,
                        onPlanarFinishPolygon = ::finishPlanarPolygon,
                        onPlanarClearSurface = { clearPlanarSelection(removeKeyframes = true) },
                        selectedPlanarManualPointIndex = selectedPlanarManualPointIndex,
                        onDeleteSelectedPlanarPoint = {
                            if (selectedPlanarManualPointIndex >= 0) {
                                viewModel.removePlanarPoint(selectedPlanarManualPointIndex, selectedPlanarPointKind)
                            }
                            selectedPlanarManualPointIndex = -1
                        },
                        onCancelAutoTrack = { viewModel.cancelAutoTrack(); viewModel.cancelMotionAutoTrack(); viewModel.cancelPlanarAutoTrack() },
                        onToggleTrackingPause = { if (state.isTrackingPaused) viewModel.resumeAutoTrack() else viewModel.pauseAutoTrack() },
                        onOpen3DTest = { showPlaneGrid = !showPlaneGrid },
                        onOpenTrackerTools = { activeToolPopup = "Tracker Settings" },
                        onOpenToolSettings = { tool -> selectedTrackingMode = when (tool) {
                            "3D Cam Tracker" -> "3D Cam Track"
                            "Motion Tracker" -> "Motion Tracking"
                            else -> "Planar Tracker"
                        }; activeToolPopup = tool },
                        onOpenReconstruction = { showReconstructionViewport = !showReconstructionViewport },
                        isReconstructionOpen = showReconstructionViewport,
                        cleanupAvailable = cleanupAvailable,
                        cleanupBrushMode = cleanupBrushMode,
                        cleanupBrushColorArgb = cleanupBrushColorArgb,
                        cleanupBrushColors = cleanupBrushColors,
                        cleanupBrushRadiusPx = cleanupBrushRadiusPx,
                        onCleanupBrushModeChanged = { mode ->
                            viewModel.updateOverlaySettings("cleanup_mode") { it.copy(cleanupBrushMode = mode,
                                cleanupBrushColors = if (mode == "OFF") emptyList() else it.cleanupBrushColors,
                                cleanupBrushColorArgb = if (mode == "OFF") 0xFFFF5252.toInt() else it.cleanupBrushColorArgb) }
                            cleanupBrushMode = mode
                            if (mode == "OFF") {
                                cleanupBrushColors = emptyList()
                                cleanupBrushColorArgb = 0xFFFF5252.toInt()
                            }
                        },
                        onCleanupBrushColorChanged = { color ->
                            viewModel.updateOverlaySettings("cleanup_color") { it.copy(cleanupBrushColorArgb = color, cleanupBrushColors = if (color in it.cleanupBrushColors) it.cleanupBrushColors else it.cleanupBrushColors + color) }
                            cleanupBrushColorArgb = color
                            if (color !in cleanupBrushColors) cleanupBrushColors = cleanupBrushColors + color
                        },
                        onCleanupBrushRadiusChanged = { cleanupBrushRadiusPx = it.coerceIn(4f, 90f) },
                        modifier = Modifier
                            .align(Alignment.CenterEnd)
                            .width(drawerWidth)
                            .fillMaxHeight()
                            .background(PanelBackground)
                            .padding(8.dp)
                    )
                }
            }
            if (!fullscreen) {
                EditorBottomBar(
                    selected = selectedBottomTab,
                    onSelected = { tab ->
                        selectedBottomTab = tab
                        when (tab) {
                            "Select" -> { pointInteractionMode = "SELECT"; activeToolPopup = null }
                            "Object" -> activeToolPopup = "Test Object"
                            "Track" -> activeToolPopup = null
                            "3D" -> { showReconstructionViewport = true; activeToolPopup = null }
                            "Tools" -> activeToolPopup = null
                        }
                    }
                )
            }

        }

        state.proxyGenerationProgress?.let { progress ->
            val fraction = if (progress.second <= 0) 0f else
                (progress.first.toFloat() / progress.second).coerceIn(0f, 1f)
            Box(
                Modifier.align(Alignment.TopCenter)
                    .padding(top = 8.dp)
                    .background(PanelBackground.copy(alpha = 0.94f), RoundedCornerShape(8.dp))
                    .padding(horizontal = 12.dp, vertical = 7.dp)
            ) {
                Text(
                    "Preparing video proxies · ${progress.first}/${progress.second} · ${(fraction * 100).toInt()}%",
                    color = TextSecondary, fontSize = 11.sp
                )
            }
        }

        if (activeToolPopup != null) {
            TrackingToolPopup(
                title = activeToolPopup!!,
                currentFrame = state.playback.currentFrame + 1,
                frameCount = state.playback.frameCount,
                trackPointCount = state.trackingPointsByFrame[state.playback.currentFrame].orEmpty().size,
                anchorSegmentCount = state.anchorSegmentsByFrame[state.playback.currentFrame].orEmpty().size,
                showAnchor = showAnchorOverlay,
                showAnchorPin = showAnchorPin,
                colmapRecoveryEnabled = colmapRecoveryEnabled,
                pointInteractionMode = pointInteractionMode,
                onPointInteractionModeChanged = { pointInteractionMode = it },
                motionSearchMode = state.motionPoints.firstOrNull { it.id == selectedMotionPointId }?.searchMode ?: motionSearchMode,
                onMotionSearchModeChanged = { mode ->
                    motionSearchMode = mode
                    selectedMotionPointId?.let { viewModel.setMotionPointSearchMode(it, mode) }
                },
                motionSearchRadiusPx = state.motionPoints.firstOrNull { it.id == selectedMotionPointId }?.searchRadiusPx ?: motionSearchRadiusPx,
                onMotionSearchRadiusChanged = { radius ->
                    val safeRadius = radius.coerceIn(12f, 240f)
                    if (selectedMotionPointId == null) viewModel.updateOverlaySettings("motion_search_radius") { it.copy(motionSearchRadiusPx = safeRadius) }
                    motionSearchRadiusPx = safeRadius
                    selectedMotionPointId?.let { viewModel.setMotionPointSearchRadius(it, radius) }
                },
                motionTrackEndFrame = motionTrackEndFrame,
                onMotionTrackEndFrameChanged = { motionTrackEndFrame = it.coerceIn(state.playback.currentFrame, (state.playback.frameCount - 1).coerceAtLeast(0)) },
                reconstructionMode = state.reconstructionMode,
                onReconstructionModeChanged = viewModel::setReconstructionMode,
                planarSelectionTool = planarSelectionTool,
                onPlanarSelectionToolChanged = ::selectPlanarSelectionTool,
                planarFeatureMode = planarFeatureMode,
                onPlanarFeatureModeChanged = { planarFeatureMode = it },
                planarPointCount = if (planarSelectionTool == "Manual Points") {
                                (currentPlanarManualSeedPoints).size
                            } else planarSurface?.boundary?.size ?: state.planarDraftPoints.size,
                planarManualPointCount = if (planarSelectionTool == "Manual Points") {
                    (currentPlanarManualSeedPoints).size
                } else state.planarManualPoints.size,
                planarManualSearchRadiusPx = planarManualSearchRadiusPx,
                onPlanarManualSearchRadiusChanged = { planarManualSearchRadiusPx = it.coerceIn(12f, 240f) },
                onPlanarFinishPolygon = ::finishPlanarPolygon,
                onPlanarClearSurface = { clearPlanarSelection(removeKeyframes = true) },
                onClearMotionPoints = viewModel::clearMotionPoints,
                showPlaneGrid = showPlaneGrid,
                onPlaneGridChanged = { viewModel.updateOverlaySettings("plane_grid_visibility") { s -> s.copy(showPlaneGrid = it) }; showPlaneGrid = it },
                showTestObject = showTestObject,
                onTestObjectChanged = { viewModel.updateOverlaySettings("test_object_visibility") { s -> s.copy(showTestObject = it) }; showTestObject = it },
                testObjectTranslationX = testObjectTranslationX,
                testObjectTranslationY = testObjectTranslationY,
                testObjectTranslationZ = testObjectTranslationZ,
                testObjectScale = testObjectScale,
                testObjectRotationX = testObjectRotationX,
                testObjectRotationY = testObjectRotationY,
                testObjectRotationZ = testObjectRotationZ,
                onTestObjectTranslationChanged = { x, y, z -> viewModel.updateOverlaySettings("test_object_translation") { it.copy(testObjectTranslationX = x, testObjectTranslationY = y, testObjectTranslationZ = z) }; testObjectTranslationX = x; testObjectTranslationY = y; testObjectTranslationZ = z },
                onTestObjectScaleChanged = { val scale = it.coerceIn(0.1f, 5f); viewModel.updateOverlaySettings("test_object_scale") { s -> s.copy(testObjectScale = scale) }; testObjectScale = scale },
                onTestObjectRotationChanged = { x, y, z -> viewModel.updateOverlaySettings("test_object_rotation") { it.copy(testObjectRotationX = x, testObjectRotationY = y, testObjectRotationZ = z) }; testObjectRotationX = x; testObjectRotationY = y; testObjectRotationZ = z },
                onResetTestObjectTransform = {
                    viewModel.updateOverlaySettings("test_object_reset") { it.copy(testObjectTranslationX = 0f, testObjectTranslationY = 0f, testObjectTranslationZ = 0f, testObjectScale = 1f, testObjectRotationX = 0f, testObjectRotationY = 0f, testObjectRotationZ = 0f) }
                    testObjectTranslationX = 0f; testObjectTranslationY = 0f; testObjectTranslationZ = 0f
                    testObjectScale = 1f; testObjectRotationX = 0f; testObjectRotationY = 0f; testObjectRotationZ = 0f
                },
                planeGridTranslationX = planeGridTranslationX,
                planeGridTranslationY = planeGridTranslationY,
                planeGridTranslationZ = planeGridTranslationZ,
                planeGridScale = planeGridScale,
                onPlaneGridScaleChanged = { val scale = it.coerceIn(0.1f, 5f); viewModel.updateOverlaySettings("plane_grid_scale") { s -> s.copy(planeGridScale = scale) }; planeGridScale = scale },
                planeGridRotationX = planeGridRotationX,
                planeGridRotationY = planeGridRotationY,
                planeGridRotationZ = planeGridRotationZ,
                onPlaneGridTranslationChanged = { x, y, z ->
                    viewModel.updateOverlaySettings("plane_grid_translation") { it.copy(planeGridTranslationX = x, planeGridTranslationY = y, planeGridTranslationZ = z) }
                    planeGridTranslationX = x; planeGridTranslationY = y; planeGridTranslationZ = z
                },
                onPlaneGridRotationChanged = { x, y, z ->
                    viewModel.updateOverlaySettings("plane_grid_rotation") { it.copy(planeGridRotationX = x, planeGridRotationY = y, planeGridRotationZ = z) }
                    planeGridRotationX = x; planeGridRotationY = y; planeGridRotationZ = z
                },
                onResetPlaneGridTransform = {
                    viewModel.updateOverlaySettings("plane_grid_reset") { it.copy(planeGridTranslationX = 0f, planeGridTranslationY = 0f, planeGridTranslationZ = 0f, planeGridScale = 1f, planeGridRotationX = 0f, planeGridRotationY = 0f, planeGridRotationZ = 0f) }
                    planeGridTranslationX = 0f; planeGridTranslationY = 0f; planeGridTranslationZ = 0f
                    planeGridScale = 1f
                    planeGridRotationX = 0f; planeGridRotationY = 0f; planeGridRotationZ = 0f
                },
                anchorX = state.anchorPositionX,
                anchorY = state.anchorPositionY,
                anchorZ = state.anchorPositionZ,
                defaultAnchorX = state.defaultAnchorX,
                defaultAnchorY = state.defaultAnchorY,
                defaultAnchorZ = state.defaultAnchorZ,
                anchorAxisLength = state.anchorAxisLength,
                anchorLineWidthDp = anchorLineWidthDp,
                logoRotationX = logoRotationX,
                logoRotationY = logoRotationY,
                logoRotationZ = logoRotationZ,
                onLogoRotationChanged = { x, y, z -> viewModel.updateOverlaySettings("logo_rotation") { it.copy(logoRotationX = x, logoRotationY = y, logoRotationZ = z) }; logoRotationX = x; logoRotationY = y; logoRotationZ = z },
                onAnchorChanged = { viewModel.updateOverlaySettings("anchor_visibility") { s -> s.copy(showAnchorOverlay = it) }; showAnchorOverlay = it },
                onAnchorPinChanged = { viewModel.updateOverlaySettings("anchor_pin_visibility") { s -> s.copy(showAnchorPin = it) }; showAnchorPin = it },
                onColmapRecoveryChanged = { colmapRecoveryEnabled = it },
                onAnchorPositionChanged = viewModel::setAnchorPosition,
                onAnchorAxisLengthChanged = viewModel::setAnchorAxisLength,
                onAnchorLineWidthChanged = { viewModel.updateOverlaySettings("anchor_line_width") { s -> s.copy(anchorLineWidthDp = it) }; anchorLineWidthDp = it },
                onResetAnchor = viewModel::resetAnchorPosition,
                showTracks = showTrackPointsOverlay,
                showMotionPlanarPoints = showMotionPlanarPoints,
                onMotionPlanarPointsChanged = { viewModel.updateOverlaySettings("motion_planar_visibility") { s -> s.copy(showMotionPlanarPoints = it) }; showMotionPlanarPoints = it },
                markerColorArgb = markerColorArgb,
                markerSizeDp = markerSizeDp,
                markerOutline = markerOutline,
                markerOpacity = markerOpacity,
                popupTransparency = popupTransparency,
                onPopupTransparencyChanged = { dragging -> popupTransparency = if (dragging) 1f else 0f },
                motionPinRotationDegrees = motionPinRotationDegrees,
                onMotionPinRotationChanged = { viewModel.updateOverlaySettings("motion_pin_rotation") { s -> s.copy(motionPinRotationDegrees = it) }; motionPinRotationDegrees = it },
                onMarkerOpacityChanged = { viewModel.updateOverlaySettings("marker_opacity") { s -> s.copy(markerOpacity = it) }; markerOpacity = it },
                onMarkerColorChanged = { viewModel.updateOverlaySettings("marker_color") { s -> s.copy(markerColorArgb = it) }; markerColorArgb = it },
                onMarkerSizeChanged = { viewModel.updateOverlaySettings("marker_size") { s -> s.copy(markerSizeDp = it) }; markerSizeDp = it },
                onMarkerOutlineChanged = { viewModel.updateOverlaySettings("marker_outline") { s -> s.copy(markerOutline = it) }; markerOutline = it },
                onTracksChanged = { viewModel.updateOverlaySettings("track_overlay_visibility") { s -> s.copy(showTrackPointsOverlay = it) }; showTrackPointsOverlay = it },
                onDismiss = { activeToolPopup = null }
            )
        }
    }
}

@Composable
private fun ViewerPanel(
    bitmap: Bitmap?,
    videoPlayer: ExoPlayer?,
    renderVideoSurface: Boolean,
    trackingPoints: List<com.trackstudio.app.tracking.CameraFeatureObservation>,
    anchorSegments: List<TrackingAnchorSegment>,
    showAnchorAxes: Boolean,
    showAnchorPin: Boolean,
    showPlaneGrid: Boolean,
    showTestObject: Boolean,
    cameraPose: CameraPose?,
    cameraIntrinsics: CameraIntrinsics?,
    cameraLandmarks: List<CameraLandmark>,
    testObjectTranslationX: Float,
    testObjectTranslationY: Float,
    testObjectTranslationZ: Float,
    testObjectScale: Float,
    testObjectRotationX: Float,
    testObjectRotationY: Float,
    testObjectRotationZ: Float,
    trackingMarkerStyle: String,
    logoRotationX: Float,
    logoRotationY: Float,
    logoRotationZ: Float,
    motionObservations: List<com.trackstudio.app.motion.model.MotionTrackObservation>,
    motionPoints: List<com.trackstudio.app.motion.model.MotionPoint>,
    motionPinAngles: Map<String, Float>,
    selectedMotionPointId: String?,
    selectedMotionSearchRadiusPx: Float,
    onMotionSearchRadiusChanged: (Float) -> Unit,
    onMotionPointSelected: (String?) -> Unit,
    onMotionPointMoved: (String, Float, Float) -> Unit,
    onDeleteSelectedMotionPoint: () -> Unit,
    onRetrackSelectedMotionPoint: () -> Unit,
    onImageCoordinateTap: ((Float, Float) -> Unit)?,
    onPlanarCoordinateTap: ((Float, Float) -> Unit)?,
    pointPlacementEnabled: Boolean,
    onPlanarPointMoveStarted: (() -> Unit)?,
    onPlanarPointMoved: ((Int, Float, Float) -> Unit)?,
    onPlanarPointMoveFinished: (() -> Unit)?,
    planarBoundary: List<PlanarPoint>,
    planarReferenceBoundary: List<PlanarPoint>,
    connectPlanarBoundary: Boolean,
    planeGridTranslationX: Float,
    planeGridTranslationY: Float,
    planeGridTranslationZ: Float,
    planeGridScale: Float,
    planeGridRotationX: Float,
    planeGridRotationY: Float,
    planeGridRotationZ: Float,
    planarManualPoints: List<PlanarPoint>,
    planarManualSearchRadiusPx: Float,
    onPlanarManualSearchRadiusChanged: (Float) -> Unit,
    allowPointEditing: Boolean,
    trackingCoordinateWidth: Int,
    trackingCoordinateHeight: Int,
    showTrackPointsOverlay: Boolean,
    showMotionPlanarPoints: Boolean,
    cleanupBrushActive: Boolean,
    onCleanupStroke: ((List<Offset>) -> Unit)?,
    onPlanarPointSelected: ((String, Int) -> Unit)?,
    selectedPlanarPointIndex: Int,
    selectedPlanarPointKind: String,
    isPlanarTrackerView: Boolean,
    onDeleteSelectedPlanarPoint: () -> Unit,
    markerColorArgb: Int,
    markerSizeDp: Float,
    markerOutline: Boolean,
    markerOpacity: Float,
    anchorLineWidthDp: Float,
    isLoading: Boolean,
    errorMessage: String?,
    zoom: Float,
    onZoomChanged: (Float) -> Unit,
    compact: Boolean,
    fullscreen: Boolean,
    onToggleFullscreen: () -> Unit,
    modifier: Modifier = Modifier
) {
    val shape =
        if (fullscreen) RoundedCornerShape(0.dp)
        else RoundedCornerShape(12.dp)

    Box(
        modifier = modifier
            .clip(shape)
            .border(
                BorderStroke(
                    if (fullscreen) 0.dp else 1.dp,
                    PanelBorder
                ),
                shape
            )
    ) {
        ViewerCanvas(
            bitmap = bitmap,
            trackingPoints = if (showTrackPointsOverlay) trackingPoints else emptyList(),
            trackingPointColor = Color(markerColorArgb.toLong() and 0xFFFFFFFFL),
            trackingPointSizeDp = markerSizeDp,
            trackingPointOutline = markerOutline,
            trackingPointOpacity = markerOpacity,
            anchorSegments = anchorSegments,
            showAnchorAxes = showAnchorAxes,
            showAnchorPin = showAnchorPin,
            trackingMarkerStyle = trackingMarkerStyle,
            logoRotationX = logoRotationX,
            logoRotationY = logoRotationY,
            logoRotationZ = logoRotationZ,
            motionObservations = motionObservations,
            motionPoints = motionPoints,
            motionPinAngles = motionPinAngles,
            selectedMotionPointId = selectedMotionPointId,
            selectedMotionSearchRadiusPx = selectedMotionSearchRadiusPx,
            onMotionPointSelected = onMotionPointSelected,
            onMotionPointMoved = onMotionPointMoved,
            onImageCoordinateTap = onImageCoordinateTap,
            onPlanarCoordinateTap = onPlanarCoordinateTap,
            pointPlacementEnabled = pointPlacementEnabled,
            onPlanarPointMoveStarted = onPlanarPointMoveStarted,
            onPlanarPointMoved = onPlanarPointMoved,
            onPlanarPointMoveFinished = onPlanarPointMoveFinished,
            onPlanarPointSelected = onPlanarPointSelected,
            showTrackPointMarkers = showMotionPlanarPoints,
            cleanupBrushActive = cleanupBrushActive,
            onCleanupStroke = onCleanupStroke,
            videoPlayer = videoPlayer,
            renderVideoSurface = renderVideoSurface,
            planarBoundary = planarBoundary,
            planarReferenceBoundary = planarReferenceBoundary,
            connectPlanarBoundary = connectPlanarBoundary,
            showPlaneGrid = showPlaneGrid,
            showTestObject = showTestObject,
            cameraPose = cameraPose,
            cameraIntrinsics = cameraIntrinsics,
            cameraLandmarks = cameraLandmarks,
            testObjectTranslationX = testObjectTranslationX,
            testObjectTranslationY = testObjectTranslationY,
            testObjectTranslationZ = testObjectTranslationZ,
            testObjectScale = testObjectScale,
            testObjectRotationX = testObjectRotationX,
            testObjectRotationY = testObjectRotationY,
            testObjectRotationZ = testObjectRotationZ,
            planeGridTranslationX = planeGridTranslationX,
            planeGridTranslationY = planeGridTranslationY,
            planeGridTranslationZ = planeGridTranslationZ,
            planeGridScale = planeGridScale,
            planeGridRotationX = planeGridRotationX,
            planeGridRotationY = planeGridRotationY,
            planeGridRotationZ = planeGridRotationZ,
            planarManualPoints = planarManualPoints,
            planarManualSearchRadiusPx = planarManualSearchRadiusPx,
            allowPointEditing = allowPointEditing,
            trackingCoordinateWidth = trackingCoordinateWidth,
            trackingCoordinateHeight = trackingCoordinateHeight,
            anchorStrokeDp = anchorLineWidthDp,
            isLoading = isLoading,
            requestedZoom = zoom,
            onZoomChanged = onZoomChanged,
            backgroundColor = ViewerBackground,
            showZoomLabel = false,
            modifier = Modifier.fillMaxSize()
        )



        if (showTrackPointsOverlay && trackingPoints.isNotEmpty()) {
            Text(
                text = "TRACKED AREA · ${trackingPoints.size} FEATURES",
                color = Color(0xFF00E5FF),
                fontSize = 10.sp,
                modifier = Modifier
                    .align(Alignment.BottomStart)
                    .padding(10.dp)
                    .clip(RoundedCornerShape(8.dp))
                    .background(Color(0xCC0B1220))
                    .padding(horizontal = 9.dp, vertical = 6.dp)
            )
        }

        if (errorMessage != null) {
            Text(
                text = errorMessage,
                color = MaterialTheme.colorScheme.error,
                fontSize = 12.sp,
                modifier = Modifier
                    .align(Alignment.BottomCenter)
                    .padding(10.dp)
                    .clip(RoundedCornerShape(8.dp))
                    .background(Color(0xCC0B1220))
                    .padding(horizontal = 10.dp, vertical = 6.dp)
            )
        }
    }
}

@Composable
private fun AxisLegend(
    compact: Boolean,
    modifier: Modifier = Modifier
) {
    OverlayChip(
        modifier = modifier,
        compact = compact
    ) {
        AxisLabel("+X", AccentError, compact)
        AxisLabel("+Y", AccentSuccess, compact)
        AxisLabel("+Z", AccentPrimary, compact)
    }
}

@Composable
private fun OverlayChip(
    modifier: Modifier = Modifier,
    compact: Boolean,
    onClick: (() -> Unit)? = null,
    content: @Composable androidx.compose.foundation.layout.RowScope.() -> Unit
) {
    val shape = RoundedCornerShape(10.dp)

    Row(
        modifier = modifier
            .clip(shape)
            .background(Color(0xCC0B1220))
            .border(BorderStroke(1.dp, PanelBorder), shape)
            .then(
                if (onClick != null) Modifier.clickable(onClick = onClick)
                else Modifier
            )
            .padding(
                horizontal = if (compact) 8.dp else 12.dp,
                vertical = if (compact) 5.dp else 8.dp
            ),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        content = content
    )
}

@Composable
private fun AxisLabel(
    text: String,
    color: Color,
    compact: Boolean
) {
    Text(
        text = text,
        color = color,
        fontSize = if (compact) 11.sp else 12.sp
    )
}


@Composable
private fun EditorBottomBar(selected: String, onSelected: (String) -> Unit) {
    val items = listOf(
        Triple("Select", "➤", "Select"),
        Triple("Object", "⬡", "Object"),
        Triple("Track", "◎", "Track"),
        Triple("3D", "◇", "3D"),
        Triple("Tools", "🔧", "Tools")
    )
    Row(
        Modifier.fillMaxWidth().background(Color(0xFF090D17))
            .padding(horizontal = 10.dp, vertical = 7.dp),
        horizontalArrangement = Arrangement.spacedBy(4.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        items.forEach { (key, glyph, label) ->
            val active = selected == key
            Column(
                Modifier.weight(1f).clip(RoundedCornerShape(18.dp))
                    .background(if (active) Color(0xFF172B45) else Color.Transparent)
                    .clickable { onSelected(key) }.padding(vertical = 7.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(2.dp)
            ) {
                Text(glyph, color = if (active) AccentPrimary else Color(0xFF9AA6C5), fontSize = 22.sp)
                Text(label, color = if (active) AccentPrimary else TextPrimary, fontSize = 10.sp,
                    fontWeight = if (active) androidx.compose.ui.text.font.FontWeight.SemiBold else androidx.compose.ui.text.font.FontWeight.Normal)
            }
        }
    }
}
