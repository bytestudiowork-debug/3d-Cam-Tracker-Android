package com.trackstudio.app.viewmodel

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.util.LruCache
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import com.trackstudio.app.playback.FrameSource
import com.trackstudio.app.playback.PlaybackController
import com.trackstudio.app.playback.PlaybackState
import com.trackstudio.app.tracking.CameraLandmark
import com.trackstudio.app.tracking.CameraIntrinsics
import com.trackstudio.app.tracking.CameraPose
import com.trackstudio.app.tracking.CameraTrackingEngine
import com.trackstudio.app.tracking.TracketStyleCameraTrackingEngine
import com.trackstudio.app.tracking.GlobalReconstructionEngine
import com.trackstudio.app.tracking.ReconstructionMode
import com.trackstudio.app.tracking.ReconstructionEngine
import com.trackstudio.app.tracking.CameraTrackingProgress
import com.trackstudio.app.tracking.TrackingAnchorProjector
import com.trackstudio.app.tracking.TrackingAnchorSegment
import com.trackstudio.app.tracking.TrackingAnchorContext
import com.trackstudio.app.tracking.AnchorWorldPosition
import com.trackstudio.app.tracking.OpenCvRuntime
import com.trackstudio.app.tracking.PlanarPoint
import com.trackstudio.app.tracking.PlanarSurface
import com.trackstudio.app.tracking.PlanarTrackingEngine
import com.trackstudio.app.tracking.PlanarTrackingMode
import com.trackstudio.app.data.io.VideoPreviewDecoder
import com.trackstudio.app.data.io.SequentialVideoFrameDecoder
import com.trackstudio.app.data.io.VideoMp4ProxyGenerator
import com.trackstudio.app.data.io.VideoImportProbe
import com.trackstudio.app.data.io.VideoProxyGenerator
import com.trackstudio.app.data.io.VideoProxyPolicy
import com.trackstudio.app.data.io.ProxyProgress
import com.trackstudio.app.util.FileUtils
import com.trackstudio.app.motion.api.MotionTrackingEngine
import com.trackstudio.app.motion.model.MotionPoint
import com.trackstudio.app.viewmodel.EditorKeyframe
import com.trackstudio.app.motion.model.MotionSearchMode
import com.trackstudio.app.motion.model.MotionTrackObservation
import com.trackstudio.app.motion.model.MotionTrackHistory
import com.trackstudio.app.motion.model.MotionTrackStatus
import com.trackstudio.app.motion.opencv.OpenCvMotionTrackingEngine
import com.trackstudio.app.planar.MultiFeaturePlanarTracker
import com.trackstudio.app.planar.PointBasedPlanarTracker
import com.trackstudio.app.planar.PlanarTrackingVariant
import com.trackstudio.app.planar.SurfaceFeaturePoint
import com.trackstudio.app.planar.SurfaceRegion
import java.io.File
import kotlinx.coroutines.withContext
import org.opencv.android.Utils
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.imgproc.Imgproc
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Deferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.async
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withPermit
import java.util.concurrent.ConcurrentHashMap
import kotlin.math.max

data class CameraTrackingSummary(
    val registeredCameras: Int,
    val totalFrames: Int,
    val landmarkCount: Int,
    val inlierRatio: Double,
    val initialPairFrames: Pair<Int, Int>?,
    val meanReprojectionErrorPx: Double = 0.0,
    val globalPositioningApplied: Boolean = false,
    val globalPositioningInitialCost: Double = Double.NaN,
    val globalPositioningFinalCost: Double = Double.NaN,
    val globalPositioningIterations: Int = 0,
    val globalPositioningStatus: String = "Not run",
    val viewGraphEdgeCount: Int = 0,
    val viewGraphAcceptedEdgeCount: Int = 0,
    val globalRotationIterations: Int = 0
)

data class ViewerOverlaySettings(
    val cleanupBrushMode: String = "OFF", val cleanupBrushColorArgb: Int = 0xFFFF5252.toInt(),
    val cleanupBrushColors: List<Int> = emptyList(), val cleanupBrushRadiusPx: Float = 18f,
    val markerColorArgb: Int = 0xFF00E5FF.toInt(), val markerSizeDp: Float = 3f, val markerOutline: Boolean = false,
    val markerOpacity: Float = 0.78f, val motionPinRotationDegrees: Float = 0f,
    val showAnchorOverlay: Boolean = false, val showAnchorPin: Boolean = false, val showPlaneGrid: Boolean = false,
    val showTestObject: Boolean = false,
    val testObjectTranslationX: Float = 0f, val testObjectTranslationY: Float = 0f, val testObjectTranslationZ: Float = 0f,
    val testObjectScale: Float = 1f, val testObjectRotationX: Float = 0f, val testObjectRotationY: Float = 0f, val testObjectRotationZ: Float = 0f,
    val planeGridTranslationX: Float = 0f, val planeGridTranslationY: Float = 0f, val planeGridTranslationZ: Float = 0f,
    val planeGridScale: Float = 1f, val planeGridRotationX: Float = 0f, val planeGridRotationY: Float = 0f, val planeGridRotationZ: Float = 0f,
    val trackingMarkerStyle: String = "PIN", val logoRotationX: Float = 0f, val logoRotationY: Float = 0f, val logoRotationZ: Float = 0f,
    val anchorLineWidthDp: Float = 2.2f, val motionSearchRadiusPx: Float = 36f, val planarManualSearchRadiusPx: Float = 36f,
    val showMotionPlanarPoints: Boolean = true, val showTrackPointsOverlay: Boolean = false
)

data class ViewerUiState(
    val playback: PlaybackState = PlaybackState(),
    val currentBitmap: Bitmap? = null,
    val videoPlaybackProxyUri: Uri? = null,
    val isLoadingFrame: Boolean = false,
    val errorMessage: String? = null,
    val thumbnails: Map<Int, Bitmap> = emptyMap(),
    val isAutoTracking: Boolean = false,
    val isTrackingPaused: Boolean = false,
    val trackingProgress: CameraTrackingProgress? = null,
    val trackingError: String? = null,
    val trackingSummary: CameraTrackingSummary? = null,
    val reconstructionMode: ReconstructionMode = ReconstructionMode.CUSTOM,
    val trackingPointsByFrame: Map<Int, List<com.trackstudio.app.tracking.CameraFeatureObservation>> = emptyMap(),
    val cameraSolveAvailable: Boolean = false,
    val cameraPoses: List<CameraPose> = emptyList(),
    val cameraLandmarks: List<CameraLandmark> = emptyList(),
    val cameraIntrinsics: CameraIntrinsics? = null,
    val trackingExportMessage: String? = null,
    val anchorSegmentsByFrame: Map<Int, List<TrackingAnchorSegment>> = emptyMap(),
    val anchorPositionX: Double = 0.0,
    val anchorPositionY: Double = 0.0,
    val anchorPositionZ: Double = 0.0,
    val defaultAnchorX: Double = 0.0,
    val defaultAnchorY: Double = 0.0,
    val defaultAnchorZ: Double = 0.0,
    val anchorAxisLength: Double = 0.1,
    val proxyGenerationProgress: Pair<Int, Int>? = null,
    val proxyGenerationError: String? = null,
    val motionPoints: List<MotionPoint> = emptyList(),
    val motionObservationsByFrame: Map<Int, List<MotionTrackObservation>> = emptyMap(),
    val motionStartFrame: Int = 0,
    val motionTrackingProgress: Float = 0f,
    val isMotionTracking: Boolean = false,
    val motionTrackingError: String? = null,
    val planarBoundariesByFrame: Map<Int, List<PlanarPoint>> = emptyMap(),
    val planarDraftPoints: List<PlanarPoint> = emptyList(),
    val planarManualPoints: List<PlanarPoint> = emptyList(),
    val planarObjectOffsetXDp: Float = 0f,
    val planarObjectOffsetYDp: Float = 0f,
    val planarObjectRotationX: Float = 0f,
    val planarObjectRotationY: Float = 0f,
    val isPlanarTracking: Boolean = false,
    val planarTrackingProgress: Float = 0f,
    val lastCompletedTrackingMode: String? = null,
    val planarTrackingError: String? = null,
    val editorKeyframes: List<EditorKeyframe> = emptyList(),
    val overlaySettings: ViewerOverlaySettings = ViewerOverlaySettings(),
    val canUndo: Boolean = false,
    val canRedo: Boolean = false
)

private data class EditorSnapshot(
    val anchorPositionX: Double,
    val anchorPositionY: Double,
    val anchorPositionZ: Double,
    val anchorAxisLength: Double,
    val trimStartFrame: Int,
    val trimEndFrame: Int,
    val motionPoints: List<MotionPoint>,
    val motionObservationsByFrame: Map<Int, List<MotionTrackObservation>>,
    val motionStartFrame: Int,
    val motionTrackingProgress: Float,
    val planarTrackingProgress: Float,
    val lastCompletedTrackingMode: String?,
    val planarBoundariesByFrame: Map<Int, List<PlanarPoint>>,
    val planarDraftPoints: List<PlanarPoint>,
    val planarManualPoints: List<PlanarPoint>,
    val planarObjectOffsetXDp: Float,
    val planarObjectOffsetYDp: Float,
    val planarObjectRotationX: Float,
    val planarObjectRotationY: Float,
    val trackingPointsByFrame: Map<Int, List<com.trackstudio.app.tracking.CameraFeatureObservation>>,
    val cameraPoses: List<CameraPose>,
    val cameraLandmarks: List<CameraLandmark>,
    val trackingSummary: CameraTrackingSummary?,
    val cameraSolveAvailable: Boolean,
    val editorKeyframes: List<EditorKeyframe>,
    val overlaySettings: ViewerOverlaySettings,
    val playbackSpeed: Double
)

class ViewerViewModel(
    private val appContext: Context,
    private val customEngine: ReconstructionEngine = TracketStyleCameraTrackingEngine()
) : ViewModel() {

    companion object {
        private const val THUMBNAIL_MAX_DIMENSION = 320
        private const val MAX_TRACKING_OVERLAY_POINTS = 900
        private const val BACK_WINDOW = 2
        private const val DEFAULT_AHEAD = 3
        private const val MAX_AHEAD = 8
    }

    private var reconstructionEngine: ReconstructionEngine = customEngine

    private val _uiState = MutableStateFlow(ViewerUiState())
    val uiState: StateFlow<ViewerUiState> = _uiState.asStateFlow()

    private val undoHistory = java.util.ArrayDeque<EditorSnapshot>()
    private val redoHistory = java.util.ArrayDeque<EditorSnapshot>()
    private var lastHistoryGroup: String? = null
    private var lastHistoryTimestamp = 0L

    private var frameUris: List<Uri> = emptyList()
    private var trackingFrameUris: List<Uri> = emptyList()
    private var videoTrackingFrameUris: List<Uri> = emptyList()
    private var sourceVideoUri: Uri? = null
    private var sourceVideoFrameCount: Int = 0
    private var sourceVideoRotation: Int = 0
    private var sourceVideoWidth: Int = 0
    private var sourceVideoHeight: Int = 0
    private var sourceVideoTrackingScale: Float = 1f

    /**
     * Planar video tracking uses a bounded working resolution. The same scale
     * is exposed to the viewer so selection, tracking results, and overlays
     * all share one source-pixel coordinate system. Image-sequence tracking
     * and the existing Motion/Camera video paths retain their own scales.
     */
    val cameraVideoTrackingScale: Float
        get() = sourceVideoTrackingScale

    val planarVideoTrackingScale: Float
        get() = if (sourceVideoUri != null && sourceVideoWidth > 0 && sourceVideoHeight > 0) {
            VideoProxyPolicy.recommendedTrackingScale(
                sourceVideoWidth, sourceVideoHeight, minOf(maxDecodeDimension, 960)
            )
        } else sourceVideoTrackingScale
    private var activeProjectId: String = ""
    private var videoProxyJob: Job? = null
    private var videoPreviewDecoder: VideoPreviewDecoder? = null
    // Independent bounded read-ahead worker for original-video preview playback.
    private var videoPrefetchJob: Job? = null
    private var anchorProjectionContext: TrackingAnchorContext? = null

    private val maxHeapMb =
        Runtime.getRuntime().maxMemory() / (1024L * 1024L)

    private val maxDecodeDimension =
        if (maxHeapMb <= 192L) 1280 else 1920

    private val decodeSemaphore =
        Semaphore(if (Runtime.getRuntime().availableProcessors() >= 4) 2 else 1)

    private val bitmapCache =
        object : LruCache<Int, Bitmap>(cacheSizeKb()) {
            override fun sizeOf(key: Int, value: Bitmap): Int =
                max(1, value.byteCount / 1024)
        }

    private val inFlight = ConcurrentHashMap<Int, Deferred<Bitmap>>()

    @Volatile
    private var wantedCenter = 0

    @Volatile
    private var frameBytes = 0

    @Volatile
    private var sequenceGeneration = 0

    private var requestJob: Job? = null
    private var thumbnailJob: Job? = null
    private var trackingJob: Job? = null
    private var motionTrackingJob: Job? = null
    private var planarTrackingJob: Job? = null
    // Prevent a cancelled older run from publishing state into a newer tracking run.
    private var motionTrackingRunId = 0L
    private var planarTrackingRunId = 0L
    private var editorPersistenceJob: Job? = null
    @Volatile private var trackingResumeSignal = CompletableDeferred(Unit)
    private var thumbnailCount = 0

    private val frameSource =
        object : FrameSource {
            override fun requestFrame(index: Int) = showFrame(index)
            override suspend fun presentFrame(index: Int) = presentFrameForPlayback(index)
            override fun prefetchForward(fromIndex: Int) = prefetchAhead(fromIndex)
        }

    private val playbackController =
        PlaybackController(
            scope = viewModelScope,
            source = frameSource,
            onPlayingChanged = { playing ->
                _uiState.update {
                    it.copy(playback = it.playback.copy(isPlaying = playing))
                }
            }
        )

    fun loadSequence(
        uris: List<Uri>,
        fps: Double,
        sourceUris: List<Uri> = uris,
        videoUri: Uri? = null,
        videoFrameCount: Int = uris.size,
        sourceWidth: Int = 0,
        sourceHeight: Int = 0,
        videoRotationDegrees: Int = 0,
        projectId: String = "",
        videoTrackingScale: Float = 0.5f,
        videoProxyQuality: Int = 85
    ) {
        resumeAutoTrack()
        undoHistory.clear()
        redoHistory.clear()
        lastHistoryGroup = null
        trackingJob?.cancel()
        trackingJob = null
        motionTrackingRunId++
        planarTrackingRunId++
        motionTrackingJob?.cancel()
        motionTrackingJob = null
        planarTrackingJob?.cancel()
        planarTrackingJob = null
        videoProxyJob?.cancel()
        videoProxyJob = null
        videoPrefetchJob?.cancel()
        videoPrefetchJob = null
        requestJob?.cancel()
        thumbnailJob?.cancel()
        trackingJob?.cancel()
        videoProxyJob?.cancel()
        videoProxyJob = null
        playbackController.release()
        inFlight.values.forEach { it.cancel() }
        inFlight.clear()

        sequenceGeneration++
        videoPreviewDecoder?.close()
        videoPreviewDecoder = null
        anchorProjectionContext = null
        sourceVideoUri = videoUri
        sourceVideoFrameCount = if (videoUri != null) videoFrameCount else 0
        sourceVideoRotation = videoRotationDegrees
        sourceVideoWidth = sourceWidth
        sourceVideoHeight = sourceHeight
        sourceVideoTrackingScale = if (sourceWidth > 0 && sourceHeight > 0) {
            VideoProxyPolicy.recommendedTrackingScale(sourceWidth, sourceHeight, maxDecodeDimension)
        } else {
            videoTrackingScale.coerceIn(0.125f, 1f)
        }
        if (activeProjectId.isNotBlank() && activeProjectId != projectId) persistEditorTrackingResults()
        activeProjectId = projectId
        if (videoUri != null && uris.isEmpty()) {
            videoPreviewDecoder = VideoPreviewDecoder(
                context = appContext,
                uri = videoUri,
                rotationDegrees = videoRotationDegrees,
                sourceWidth = sourceWidth,
                sourceHeight = sourceHeight,
                // Keep interactive preview conversion bounded; tracking still uses its own working resolution.
                maxDimension = minOf(maxDecodeDimension, 1280)
            )
        }
        frameUris = uris.toList()
        trackingFrameUris = sourceUris.toList()
        videoTrackingFrameUris = emptyList()
        bitmapCache.evictAll()
        frameBytes = 0
        thumbnailCount = 0
        wantedCenter = 0

        val safeFps = fps.coerceIn(1.0, 240.0)

        playbackController.configure(
            frameCount = if (videoUri != null) videoFrameCount else frameUris.size,
            fps = safeFps,
            currentFrame = 0,
            speed = 1.0,
            rangeStartFrame = 0,
            rangeEndFrame = (if (videoUri != null) videoFrameCount else frameUris.size) - 1
        )

        val initialMode = ReconstructionMode.CUSTOM
        reconstructionEngine = customEngine
        _uiState.value = ViewerUiState(
            playback = PlaybackState(
                currentFrame = 0,
                frameCount = if (videoUri != null) videoFrameCount else frameUris.size,
                fps = safeFps,
                speed = 1.0,
                isPlaying = false,
                trimStartFrame = 0,
                trimEndFrame = (if (videoUri != null) videoFrameCount else frameUris.size) - 1
            ),
            reconstructionMode = initialMode
        )

        if (frameUris.isNotEmpty() || videoUri != null) showFrame(0)

        // Generate an optional 720p MP4 playback proxy for high-resolution SDR
        // sources. ExoPlayer uses this surface-backed file for smooth playback;
        // frame-accurate scrubbing and tracking continue to decode the original.
        if (videoUri != null && projectId.isNotBlank() && maxOf(sourceWidth, sourceHeight) > 1280) {
            startVideoPlaybackProxyGeneration(videoUri, projectId)
        }

        // Keep video as video in the editor. Playback and seeking use one
        // persistent MediaCodec decoder; do not eagerly transcode the entire
        // source into a JPEG sequence just to make the viewer playable.

        if (projectId.isNotBlank()) {
            val pendingEditorSave = editorPersistenceJob
            viewModelScope.launch(Dispatchers.IO) {
                pendingEditorSave?.join()
                val savedEditor = EditorTrackingResultStore.load(appContext, projectId)
                if (savedEditor != null && activeProjectId == projectId) {
                    _uiState.update { state ->
                        state.copy(
                            motionPoints = savedEditor.motionPoints,
                            motionObservationsByFrame = savedEditor.motionObservationsByFrame,
                            motionStartFrame = savedEditor.motionStartFrame,
                            motionTrackingProgress = savedEditor.motionTrackingProgress,
                            planarBoundariesByFrame = savedEditor.planarBoundariesByFrame,
                            planarDraftPoints = savedEditor.planarDraftPoints,
                            planarManualPoints = savedEditor.planarManualPoints,
                            planarObjectOffsetXDp = savedEditor.planarObjectOffsetXDp,
                            planarObjectOffsetYDp = savedEditor.planarObjectOffsetYDp,
                            planarObjectRotationX = savedEditor.planarObjectRotationX,
                            planarObjectRotationY = savedEditor.planarObjectRotationY,
                            planarTrackingProgress = savedEditor.planarTrackingProgress,
                            lastCompletedTrackingMode = savedEditor.lastCompletedTrackingMode,
                            editorKeyframes = savedEditor.editorKeyframes
                        )
                    }
                }
            }
            viewModelScope.launch(Dispatchers.IO) {
                val saved = TrackingResultStore.load(appContext, projectId) ?: return@launch
                if (activeProjectId != projectId) return@launch
                _uiState.update { state ->
                    state.copy(
                        trackingSummary = saved.summary,
                        trackingPointsByFrame = saved.pointsByFrame,
                        cameraSolveAvailable = saved.cameraSolveAvailable,
                        cameraPoses = saved.cameraPoses,
                        cameraLandmarks = saved.cameraLandmarks,
                        cameraIntrinsics = saved.cameraIntrinsics,
                        trackingExportMessage = null,
                        anchorSegmentsByFrame = saved.anchorSegmentsByFrame,
                        anchorPositionX = saved.anchorX,
                        anchorPositionY = saved.anchorY,
                        anchorPositionZ = saved.anchorZ,
                        defaultAnchorX = saved.defaultAnchorX,
                        defaultAnchorY = saved.defaultAnchorY,
                        defaultAnchorZ = saved.defaultAnchorZ,
                        anchorAxisLength = saved.anchorAxisLength
                    )
                }
            }
        }
    }

    private fun startVideoPlaybackProxyGeneration(uri: Uri, projectId: String) {
        val outputFile = File(
            FileUtils.projectCacheDir(appContext, projectId),
            "video_playback_proxy_720p.mp4"
        )
        videoProxyJob = viewModelScope.launch {
            try {
                val sourceInfo = withContext(Dispatchers.IO) {
                    VideoImportProbe.probe(appContext, uri)
                }
                if (sourceInfo.colorHdr) {
                    _uiState.update {
                        it.copy(
                            proxyGenerationProgress = null,
                            proxyGenerationError = "HDR playback proxy skipped: deterministic HDR-to-SDR conversion is not enabled yet. The original video will be played."
                        )
                    }
                    return@launch
                }

                val existingIsValid = withContext(Dispatchers.IO) {
                    VideoMp4ProxyGenerator.isValidProxy(outputFile, sourceInfo.hasAudio)
                }
                if (existingIsValid) {
                    if (activeProjectId == projectId && sourceVideoUri == uri) {
                        _uiState.update {
                            it.copy(
                                videoPlaybackProxyUri = Uri.fromFile(outputFile),
                                proxyGenerationProgress = null,
                                proxyGenerationError = null
                            )
                        }
                    }
                    return@launch
                }
                outputFile.delete()
                _uiState.update {
                    it.copy(proxyGenerationProgress = 0 to 100, proxyGenerationError = null)
                }
                val proxy = VideoMp4ProxyGenerator(appContext).generate(
                    sourceUri = uri,
                    outputFile = outputFile,
                    targetHeight = 720,
                    hasAudio = sourceInfo.hasAudio
                ) { percent ->
                    if (activeProjectId == projectId && sourceVideoUri == uri) {
                        _uiState.update { it.copy(proxyGenerationProgress = percent to 100) }
                    }
                }
                if (activeProjectId == projectId && sourceVideoUri == uri) {
                    _uiState.update {
                        it.copy(
                            videoPlaybackProxyUri = Uri.fromFile(proxy),
                            proxyGenerationProgress = null,
                            proxyGenerationError = null
                        )
                    }
                }
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (failure: Exception) {
                if (activeProjectId == projectId && sourceVideoUri == uri) {
                    _uiState.update {
                        it.copy(
                            proxyGenerationProgress = null,
                            proxyGenerationError = "MP4 playback proxy unavailable; original video remains active. ${failure.message ?: "Unknown transcoding error"}"
                        )
                    }
                }
            }
        }
    }

    private fun startVideoProxyGeneration(
        uri: Uri,
        frameCount: Int,
        rotationDegrees: Int,
        scale: Float,
        quality: Int,
        projectId: String
    ) {
        val viewerOutputDir = FileUtils.proxyDir(appContext, projectId, "proxy_cache")
        val viewerScale = VideoProxyPolicy.recommendedViewerScale(sourceVideoWidth, sourceVideoHeight, scale)
        _uiState.update { it.copy(proxyGenerationProgress = 0 to frameCount, proxyGenerationError = null) }
        videoProxyJob = viewModelScope.launch {
            try {
                // Editor-only preview cache. The tracking engine opens its own
                // sequential decoder and never consumes these proxy files.
                VideoProxyGenerator(appContext).generate(
                    uri = uri,
                    frameCount = frameCount,
                    rotationDegrees = rotationDegrees,
                    scale = viewerScale,
                    jpegQuality = quality,
                    outputDir = viewerOutputDir
                ).collect { progress ->
                    when (progress) {
                        is ProxyProgress.Generating ->
                            _uiState.update { it.copy(proxyGenerationProgress = progress.done to progress.total) }
                        is ProxyProgress.Done -> {
                            val viewerProxies = (0 until frameCount).map { index ->
                                Uri.fromFile(File(viewerOutputDir, "proxy_%05d.jpg".format(index)))
                            }
                            val viewerReady = viewerProxies.all { File(it.path ?: "").isFile }
                            if (viewerReady) {
                                // Stop source-decoder requests before swapping to the
                                // completed proxy sequence, avoiding stale-frame races.
                                requestJob?.cancel()
                                requestJob = null
                                inFlight.values.forEach { it.cancel() }
                                inFlight.clear()
                                frameUris = viewerProxies
                                bitmapCache.evictAll()
                                frameBytes = 0
                                videoPreviewDecoder?.close()
                                videoPreviewDecoder = null
                                _uiState.update { it.copy(proxyGenerationProgress = null, proxyGenerationError = null) }
                                showFrame(_uiState.value.playback.currentFrame)
                            } else {
                                videoTrackingFrameUris = emptyList()
                                _uiState.update {
                                    it.copy(
                                        proxyGenerationProgress = null,
                                        proxyGenerationError = "The editor preview cache is incomplete; the original video decoder will be used."
                                    )
                                }
                            }
                        }
                        is ProxyProgress.Failed -> {
                            _uiState.update { it.copy(proxyGenerationProgress = null, proxyGenerationError = progress.reason) }
                        }
                    }
                }
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (failure: Exception) {
                _uiState.update { it.copy(proxyGenerationProgress = null, proxyGenerationError = failure.message ?: "Video preview cache generation failed.") }
            }
        }
    }

    fun playPause() {
        if (_uiState.value.playback.isPlaying) playbackController.pause()
        else playbackController.play()
    }

    fun pause() = playbackController.pause()

    /** Synchronizes editor overlays/playhead with Media3 while the hardware video surface renders. */
    fun syncExternalVideoPlayback(frame: Int, isPlaying: Boolean) {
        val playback = _uiState.value.playback
        if (playback.frameCount <= 0) return
        val safeFrame = frame.coerceIn(0, playback.frameCount - 1)
        if (playback.currentFrame == safeFrame && playback.isPlaying == isPlaying) return
        playbackController.synchronizeFrame(safeFrame)
        _uiState.update { current ->
            current.copy(playback = current.playback.copy(currentFrame = safeFrame, isPlaying = isPlaying))
        }
    }

    fun nextFrame() = playbackController.nextFrame()
    fun previousFrame() = playbackController.previousFrame()
    fun firstFrame() = playbackController.firstFrame()
    fun lastFrame() = playbackController.lastFrame()
    fun seekTo(frame: Int) = playbackController.seekTo(frame)

    private fun editorSnapshot(): EditorSnapshot {
        val state = _uiState.value
        return EditorSnapshot(
            anchorPositionX = state.anchorPositionX,
            anchorPositionY = state.anchorPositionY,
            anchorPositionZ = state.anchorPositionZ,
            anchorAxisLength = state.anchorAxisLength,
            trimStartFrame = state.playback.trimStartFrame,
            trimEndFrame = if (state.playback.trimEndFrame >= 0) state.playback.trimEndFrame else (state.playback.frameCount - 1).coerceAtLeast(0),
            motionPoints = state.motionPoints,
            motionObservationsByFrame = state.motionObservationsByFrame,
            motionStartFrame = state.motionStartFrame,
            motionTrackingProgress = state.motionTrackingProgress,
            planarTrackingProgress = state.planarTrackingProgress,
            lastCompletedTrackingMode = state.lastCompletedTrackingMode,
            planarBoundariesByFrame = state.planarBoundariesByFrame,
            planarDraftPoints = state.planarDraftPoints,
            planarManualPoints = state.planarManualPoints,
            planarObjectOffsetXDp = state.planarObjectOffsetXDp,
            planarObjectOffsetYDp = state.planarObjectOffsetYDp,
            planarObjectRotationX = state.planarObjectRotationX,
            planarObjectRotationY = state.planarObjectRotationY,
            trackingPointsByFrame = state.trackingPointsByFrame,
            cameraPoses = state.cameraPoses,
            cameraLandmarks = state.cameraLandmarks,
            trackingSummary = state.trackingSummary,
            cameraSolveAvailable = state.cameraSolveAvailable,
            editorKeyframes = state.editorKeyframes,
            overlaySettings = state.overlaySettings,
            playbackSpeed = state.playback.speed
        )
    }

    private fun recordEditorHistory(group: String) {
        val now = android.os.SystemClock.uptimeMillis()
        if (lastHistoryGroup != group || now - lastHistoryTimestamp > 10000L) {
            undoHistory.addLast(editorSnapshot())
            while (undoHistory.size > 100) undoHistory.removeFirst()
        }
        lastHistoryGroup = group
        lastHistoryTimestamp = now
        redoHistory.clear()
        _uiState.update { it.copy(canUndo = undoHistory.isNotEmpty(), canRedo = false) }
    }

    private fun applyEditorSnapshot(snapshot: EditorSnapshot) {
        val state = _uiState.value
        val lastFrame = (state.playback.frameCount - 1).coerceAtLeast(0)
        val trimStart = snapshot.trimStartFrame.coerceIn(0, lastFrame)
        val trimEnd = snapshot.trimEndFrame.coerceIn(trimStart, lastFrame)
        val currentFrame = state.playback.currentFrame.coerceIn(trimStart, trimEnd)
        playbackController.setRange(trimStart, trimEnd)
        playbackController.setSpeed(snapshot.playbackSpeed)
        if (currentFrame != state.playback.currentFrame) playbackController.seekTo(currentFrame)
        val segments = anchorProjectionContext?.let {
            TrackingAnchorProjector.project(
                it,
                AnchorWorldPosition(snapshot.anchorPositionX, snapshot.anchorPositionY, snapshot.anchorPositionZ),
                snapshot.anchorAxisLength
            )
        }.orEmpty()
        _uiState.update {
            it.copy(
                playback = it.playback.copy(
                    currentFrame = currentFrame,
                    trimStartFrame = trimStart,
                    trimEndFrame = trimEnd,
                    speed = snapshot.playbackSpeed
                ),
                anchorPositionX = snapshot.anchorPositionX,
                anchorPositionY = snapshot.anchorPositionY,
                anchorPositionZ = snapshot.anchorPositionZ,
                anchorAxisLength = snapshot.anchorAxisLength,
                anchorSegmentsByFrame = segments,
                motionPoints = snapshot.motionPoints,
                motionObservationsByFrame = snapshot.motionObservationsByFrame,
                motionStartFrame = snapshot.motionStartFrame,
                motionTrackingProgress = snapshot.motionTrackingProgress,
                planarTrackingProgress = snapshot.planarTrackingProgress,
                lastCompletedTrackingMode = snapshot.lastCompletedTrackingMode,
                planarBoundariesByFrame = snapshot.planarBoundariesByFrame,
                planarDraftPoints = snapshot.planarDraftPoints,
                planarManualPoints = snapshot.planarManualPoints,
                planarObjectOffsetXDp = snapshot.planarObjectOffsetXDp,
                planarObjectOffsetYDp = snapshot.planarObjectOffsetYDp,
                planarObjectRotationX = snapshot.planarObjectRotationX,
                planarObjectRotationY = snapshot.planarObjectRotationY,
                trackingPointsByFrame = snapshot.trackingPointsByFrame,
                cameraPoses = snapshot.cameraPoses,
                cameraLandmarks = snapshot.cameraLandmarks,
                trackingSummary = snapshot.trackingSummary,
                cameraSolveAvailable = snapshot.cameraSolveAvailable,
                editorKeyframes = snapshot.editorKeyframes,
                overlaySettings = snapshot.overlaySettings,
                canUndo = undoHistory.isNotEmpty(),
                canRedo = redoHistory.isNotEmpty()
            )
        }
    }

    fun undo() {
        if (undoHistory.isEmpty()) return
        val current = editorSnapshot()
        val previous = undoHistory.removeLast()
        redoHistory.addLast(current)
        lastHistoryGroup = null
        applyEditorSnapshot(previous)
        persistEditorTrackingResults()
    }

    fun redo() {
        if (redoHistory.isEmpty()) return
        val current = editorSnapshot()
        val next = redoHistory.removeLast()
        undoHistory.addLast(current)
        while (undoHistory.size > 100) undoHistory.removeFirst()
        lastHistoryGroup = null
        applyEditorSnapshot(next)
        persistEditorTrackingResults()
    }

    fun setTimelineTrimStart(frame: Int) {
        val state = _uiState.value
        if (state.playback.frameCount <= 0) return
        val end = if (state.playback.trimEndFrame >= 0) state.playback.trimEndFrame else state.playback.frameCount - 1
        val start = frame.coerceIn(0, (end - 1).coerceAtLeast(0))
        if (start == state.playback.trimStartFrame) return
        recordEditorHistory("timeline_trim")
        playbackController.setRange(start, end)
        val current = state.playback.currentFrame.coerceIn(start, end)
        if (current != state.playback.currentFrame) playbackController.seekTo(current)
        _uiState.update { it.copy(playback = it.playback.copy(currentFrame = current, trimStartFrame = start, trimEndFrame = end)) }
    }

    fun setTimelineTrimEnd(frame: Int) {
        val state = _uiState.value
        if (state.playback.frameCount <= 0) return
        val start = state.playback.trimStartFrame.coerceIn(0, state.playback.frameCount - 1)
        val end = frame.coerceIn((start + 1).coerceAtMost(state.playback.frameCount - 1), state.playback.frameCount - 1)
        if (end == state.playback.trimEndFrame) return
        recordEditorHistory("timeline_trim")
        playbackController.setRange(start, end)
        val current = state.playback.currentFrame.coerceIn(start, end)
        if (current != state.playback.currentFrame) playbackController.seekTo(current)
        _uiState.update { it.copy(playback = it.playback.copy(currentFrame = current, trimStartFrame = start, trimEndFrame = end)) }
    }

    fun resetTimelineTrim() {
        val state = _uiState.value
        if (state.playback.frameCount <= 0) return
        val end = state.playback.frameCount - 1
        if (state.playback.trimStartFrame == 0 && state.playback.trimEndFrame == end) return
        recordEditorHistory("timeline_trim")
        playbackController.setRange(0, end)
        _uiState.update { it.copy(playback = it.playback.copy(trimStartFrame = 0, trimEndFrame = end)) }
    }


    fun setPlaybackSpeed(speed: Double) {
        val safeSpeed = speed.coerceIn(0.25, 2.0)
        if (_uiState.value.playback.speed == safeSpeed) return
        recordEditorHistory("playback_speed")
        playbackController.setSpeed(safeSpeed)
        _uiState.update {
            it.copy(playback = it.playback.copy(speed = safeSpeed))
        }
    }

    fun clearError() {
        _uiState.update { it.copy(errorMessage = null, trackingError = null) }
    }

    fun saveEditorTrackingResults() {
        persistEditorTrackingResults()
    }

    private fun persistEditorTrackingResults(): Job? {
        val projectId = activeProjectId
        if (projectId.isBlank()) return null
        val state = _uiState.value
        val snapshot = EditorTrackingResultStore.Snapshot(
            motionPoints = state.motionPoints,
            motionObservationsByFrame = state.motionObservationsByFrame,
            motionStartFrame = state.motionStartFrame,
            motionTrackingProgress = state.motionTrackingProgress,
            planarTrackingProgress = state.planarTrackingProgress,
            lastCompletedTrackingMode = state.lastCompletedTrackingMode,
            planarBoundariesByFrame = state.planarBoundariesByFrame,
            planarDraftPoints = state.planarDraftPoints,
            planarManualPoints = state.planarManualPoints,
            planarObjectOffsetXDp = state.planarObjectOffsetXDp,
            planarObjectOffsetYDp = state.planarObjectOffsetYDp,
            planarObjectRotationX = state.planarObjectRotationX,
            planarObjectRotationY = state.planarObjectRotationY,
            editorKeyframes = state.editorKeyframes
        )
        val previousSave = editorPersistenceJob
        val saveJob = viewModelScope.launch(Dispatchers.IO) {
            previousSave?.join()
            runCatching { EditorTrackingResultStore.save(appContext, projectId, snapshot) }
        }
        editorPersistenceJob = saveJob
        return saveJob
    }

    fun exportCameraSolve(destination: Uri) {
        if (!_uiState.value.cameraSolveAvailable) {
            _uiState.update { it.copy(trackingExportMessage = "Run Auto Track before exporting a camera solve.") }
            return
        }
        val projectId = activeProjectId
        _uiState.update { it.copy(trackingExportMessage = "Saving camera solve…") }
        viewModelScope.launch(Dispatchers.IO) {
            val result = runCatching {
                TrackingResultStore.exportCameraSolve(appContext, projectId, destination)
            }
            _uiState.update {
                it.copy(
                    trackingExportMessage = result.exceptionOrNull()?.message
                        ?: "Camera solve exported successfully."
                )
            }
        }
    }

    fun setAnchorPosition(x: Double, y: Double, z: Double) {
        if (!x.isFinite() || !y.isFinite() || !z.isFinite()) return
        if (x == _uiState.value.anchorPositionX && y == _uiState.value.anchorPositionY && z == _uiState.value.anchorPositionZ) return
        recordEditorHistory("anchor_position")
        val context = anchorProjectionContext
        val axisLength = _uiState.value.anchorAxisLength
        val segments = context?.let {
            TrackingAnchorProjector.project(it, AnchorWorldPosition(x, y, z), axisLength)
        }.orEmpty()
        _uiState.update {
            it.copy(anchorPositionX = x, anchorPositionY = y, anchorPositionZ = z, anchorSegmentsByFrame = segments)
        }
    }

    fun setAnchorAxisLength(length: Double) {
        if (!length.isFinite() || length <= 0.0) return
        val state = _uiState.value
        if (length == state.anchorAxisLength) return
        recordEditorHistory("anchor_axis_length")
        val segments = anchorProjectionContext?.let {
            TrackingAnchorProjector.project(it, AnchorWorldPosition(state.anchorPositionX, state.anchorPositionY, state.anchorPositionZ), length)
        }.orEmpty()
        _uiState.update { it.copy(anchorAxisLength = length, anchorSegmentsByFrame = segments) }
    }

    fun resetAnchorPosition() {
        val state = _uiState.value
        setAnchorPosition(state.defaultAnchorX, state.defaultAnchorY, state.defaultAnchorZ)
    }

    fun setReconstructionMode(mode: ReconstructionMode) {
        val state = _uiState.value
        if (state.isAutoTracking || state.isMotionTracking || state.isPlanarTracking) return
        anchorProjectionContext = null
        // Keep legacy engine implementations in source, but route the app through the
        // lightweight Tracket-style camera solver.
        reconstructionEngine = TracketStyleCameraTrackingEngine()
        _uiState.update {
            it.copy(
                reconstructionMode = ReconstructionMode.CUSTOM,
                trackingSummary = null,
                trackingError = null,
                cameraSolveAvailable = false,
                cameraPoses = emptyList(),
                cameraLandmarks = emptyList(),
                trackingExportMessage = null,
                trackingPointsByFrame = emptyMap(),
                anchorSegmentsByFrame = emptyMap()
            )
        }
    }

    fun addMotionPoint(x: Float, y: Float, searchMode: MotionSearchMode = MotionSearchMode.POINT, searchRadiusPx: Float = 36f) {
        val bitmap = _uiState.value.currentBitmap ?: return
        if (_uiState.value.isMotionTracking || !x.isFinite() || !y.isFinite()) return
        recordEditorHistory("motion_add_${java.util.UUID.randomUUID()}")
        if (x < 0f || y < 0f || x >= bitmap.width || y >= bitmap.height) return
        val trackingWidth = if (sourceVideoUri != null) (sourceVideoWidth * sourceVideoTrackingScale).toInt().coerceAtLeast(1) else bitmap.width
        val trackingHeight = if (sourceVideoUri != null) (sourceVideoHeight * sourceVideoTrackingScale).toInt().coerceAtLeast(1) else bitmap.height
        val point = MotionPoint(
            "motion-${java.util.UUID.randomUUID()}",
            x * trackingWidth / bitmap.width.toFloat(),
            y * trackingHeight / bitmap.height.toFloat(),
            searchRadiusPx = searchRadiusPx.coerceIn(12f, 240f),
            searchMode = searchMode
        )
        _uiState.update { state ->
            val frameIndex = state.playback.currentFrame
            val currentObservations = state.motionObservationsByFrame[frameIndex].orEmpty()
            val existingPoints = state.motionPoints.map { existing ->
                currentObservations.firstOrNull {
                    it.pointId == existing.id && it.status == MotionTrackStatus.TRACKED
                }?.let { existing.copy(x = it.x, y = it.y) } ?: existing
            }
            val updatedFrame = (currentObservations + MotionTrackObservation(
                pointId = point.id, frameIndex = frameIndex, x = point.x, y = point.y,
                confidence = 1f, status = MotionTrackStatus.TRACKED
            )).distinctBy { it.pointId }
            state.copy(
                motionPoints = existingPoints + point,
                motionObservationsByFrame = state.motionObservationsByFrame + (frameIndex to updatedFrame),
                editorKeyframes = run {
                    val existing = state.editorKeyframes.firstOrNull {
                        it.targetId == point.id && it.frameIndex == frameIndex
                    }
                    if (existing?.source == "MANUAL" || existing?.locked == true) state.editorKeyframes
                    else (state.editorKeyframes.filterNot {
                        it.targetId == point.id && it.frameIndex == frameIndex
                    } + EditorKeyframe(
                        id = existing?.id ?: "kf-seed-${point.id}-$frameIndex",
                        frameIndex = frameIndex, targetId = point.id, targetType = "MOTION_POINT",
                        values = listOf(point.x, point.y), source = "MANUAL"
                    ))
                },
                motionStartFrame = frameIndex,
                motionTrackingProgress = 0f,
                motionTrackingError = null
            )
        }
    }

    fun moveMotionPoint(id: String, x: Float, y: Float) {
        val current = _uiState.value
        val bitmap = current.currentBitmap ?: return
        if (current.isMotionTracking || !x.isFinite() || !y.isFinite()) return
        val trackingWidth = if (sourceVideoUri != null) (sourceVideoWidth * sourceVideoTrackingScale).toInt().coerceAtLeast(1) else bitmap.width
        val trackingHeight = if (sourceVideoUri != null) (sourceVideoHeight * sourceVideoTrackingScale).toInt().coerceAtLeast(1) else bitmap.height
        if (x < 0f || y < 0f || x >= trackingWidth || y >= trackingHeight) return
        if (current.motionPoints.none { it.id == id }) return
        val existing = current.motionPoints.first { it.id == id }
        if (existing.x == x && existing.y == y) return
        val correctionFrame = current.playback.currentFrame
        val correctedKeyframes = MotionTrackKeyframeEditor.correctPointAtFrame(
            keyframes = current.editorKeyframes,
            pointId = id,
            frameIndex = correctionFrame,
            x = x,
            y = y,
            newKeyframeId = "kf-manual-${java.util.UUID.randomUUID()}"
        )
        recordEditorHistory("motion_move_$id")
        _uiState.update { state ->
            state.copy(
                motionPoints = state.motionPoints.map { point -> if (point.id == id) point.copy(x = x, y = y) else point },
                // A drag is an explicit correction: preserve it as a MANUAL keyframe
                // and discard stale AUTO keys from this frame onward. Otherwise the
                // old trajectory can snap the point back on the next displayed frame.
                editorKeyframes = correctedKeyframes,
                motionObservationsByFrame = (
                    state.motionObservationsByFrame.mapValues { (frame, values) ->
                        if (frame >= correctionFrame) values.filterNot { it.pointId == id }
                        else values
                    }.filterValues { it.isNotEmpty() } +
                    (correctionFrame to (
                        state.motionObservationsByFrame[correctionFrame].orEmpty()
                            .filterNot { it.pointId == id } +
                            MotionTrackObservation(id, correctionFrame, x, y, 1f, MotionTrackStatus.TRACKED)
                    ))
                ).filterValues { it.isNotEmpty() },
                motionStartFrame = correctionFrame,
                motionTrackingProgress = 0f,
                motionTrackingError = null
            )
        }
    }

    fun setMotionPointSearchRadius(id: String, radiusPx: Float) {
        if (!radiusPx.isFinite() || _uiState.value.isMotionTracking) return
        val radius = radiusPx.coerceIn(12f, 240f)
        if (_uiState.value.motionPoints.firstOrNull { it.id == id }?.searchRadiusPx == radius) return
        recordEditorHistory("motion_radius_$id")
        _uiState.update { state ->
            state.copy(motionPoints = state.motionPoints.map { point ->
                if (point.id == id) point.copy(searchRadiusPx = radius) else point
            })
        }
    }

    fun setMotionPointSearchMode(id: String, searchMode: MotionSearchMode) {
        if (_uiState.value.isMotionTracking) return
        if (_uiState.value.motionPoints.firstOrNull { it.id == id }?.searchMode == searchMode) return
        recordEditorHistory("motion_mode_$id")
        _uiState.update { state ->
            state.copy(motionPoints = state.motionPoints.map { point ->
                if (point.id == id) point.copy(searchMode = searchMode) else point
            })
        }
    }

    fun removeMotionPoint(id: String) {
        if (_uiState.value.isMotionTracking) return
        if (_uiState.value.motionPoints.none { it.id == id }) return
        recordEditorHistory("motion_remove_${java.util.UUID.randomUUID()}")
        _uiState.update { state ->
            val remaining = state.motionPoints.filterNot { it.id == id }
            val observations = state.motionObservationsByFrame.mapValues { (_, values) -> values.filterNot { it.pointId == id } }
                .filterValues { it.isNotEmpty() }
            state.copy(
                motionPoints = remaining,
                motionObservationsByFrame = observations,
                motionTrackingProgress = if (remaining.isEmpty()) 0f else state.motionTrackingProgress,
                motionTrackingError = null
            )
        }
    }

    fun clearMotionPoints() {
        val initial = _uiState.value
        if (initial.isMotionTracking) return
        if (initial.motionPoints.isEmpty() && initial.editorKeyframes.none { it.targetType == "MOTION_POINT" }) return
        recordEditorHistory("motion_clear_${java.util.UUID.randomUUID()}")
        _uiState.update { state ->
            state.copy(
                motionPoints = emptyList(),
                motionObservationsByFrame = emptyMap(),
                motionStartFrame = state.playback.currentFrame,
                motionTrackingProgress = 0f,
                motionTrackingError = null,
                editorKeyframes = state.editorKeyframes.filterNot { it.targetType == "MOTION_POINT" }
            )
        }
        persistEditorTrackingResults()
    }

    fun removeEditorKeyframesForTargetType(targetType: String) {
        if (targetType.isBlank()) return
        val state = _uiState.value
        if (state.editorKeyframes.none { it.targetType == targetType }) return
        recordEditorHistory("editor_keyframes_clear_${targetType.lowercase()}")
        _uiState.update { current ->
            current.copy(editorKeyframes = current.editorKeyframes.filterNot { it.targetType == targetType })
        }
        persistEditorTrackingResults()
    }

    fun startMotionAutoTrack(
        useColmapRecovery: Boolean = true,
        pointId: String? = null,
        endFrameInclusive: Int = Int.MAX_VALUE
    ) {
        val initial = _uiState.value
        if (initial.isMotionTracking || initial.isPlanarTracking || initial.isAutoTracking) {
            _uiState.update {
                it.copy(motionTrackingError = "Another tracker is already running. Finish or cancel it before starting Motion Tracking.")
            }
            return
        }
        if (initial.motionPoints.isEmpty()) {
            _uiState.update { it.copy(motionTrackingError = "Select at least one point in the viewer before starting Motion Tracking.") }
            return
        }
        val startFrame = initial.playback.currentFrame
        val totalFrames = initial.playback.frameCount
        val trimEndFrame = initial.playback.trimEndFrame.takeIf { it >= 0 } ?: (totalFrames - 1)
        if (startFrame >= trimEndFrame) {
            _uiState.update { it.copy(motionTrackingError = "Move to a frame before the end of the footage, then start tracking.") }
            return
        }
        val trimEnd = initial.playback.trimEndFrame.takeIf { it >= 0 } ?: (totalFrames - 1)
        val endFrame = endFrameInclusive.coerceIn(startFrame + 1, trimEnd.coerceAtLeast(startFrame + 1))
        if (initial.currentBitmap == null) {
            _uiState.update { it.copy(motionTrackingError = "Wait for the current frame to finish loading.") }
            return
        }
        playbackController.pause()
        recordEditorHistory("motion_tracking_${java.util.UUID.randomUUID()}")
        motionTrackingJob?.cancel()
        val runId = ++motionTrackingRunId
        val startObservations = initial.motionObservationsByFrame[startFrame].orEmpty()
        val requestedPoints = initial.motionPoints.filter { pointId == null || it.id == pointId }
        if (pointId != null && requestedPoints.isEmpty()) {
            _uiState.update { it.copy(motionTrackingError = "The selected tracking point no longer exists.") }
            return
        }
        val points = requestedPoints.mapNotNull { point ->
            val observation = startObservations.firstOrNull { it.pointId == point.id }
            val hasTrackingHistory = initial.motionObservationsByFrame.values.any { frameObservations ->
                frameObservations.any { it.pointId == point.id }
            }
            MotionTrackSeedResolver.resolve(
                point = point,
                observation = observation,
                keyframes = initial.editorKeyframes,
                frameIndex = startFrame,
                hasTrackingHistory = hasTrackingHistory
            )
        }
        if (points.isEmpty()) {
            _uiState.update { it.copy(motionTrackingError = "No reliable start position is available on this frame. Use an exact manual keyframe or move to a frame with a tracked point.") }
            return
        }
        val trackedIds = points.mapTo(mutableSetOf()) { it.id }
        val videoUri = sourceVideoUri
        val generation = sequenceGeneration
        _uiState.update { state ->
            val seeded = points.map {
                MotionTrackObservation(it.id, startFrame, it.x, it.y, 1f, MotionTrackStatus.TRACKED)
            }
            val updatedHistory = MotionTrackHistory.beginRetrack(
                state.motionObservationsByFrame, trackedIds, startFrame, seeded, endFrame
            )
            state.copy(
                isMotionTracking = true,
                motionTrackingProgress = 0f,
                motionTrackingError = null,
                motionStartFrame = startFrame,
                motionPoints = state.motionPoints.map { original ->
                    points.firstOrNull { it.id == original.id } ?: original
                },
                motionObservationsByFrame = updatedHistory,
                editorKeyframes = points.fold(
                    state.editorKeyframes.filterNot { keyframe ->
                        keyframe.targetType == "MOTION_POINT" &&
                            keyframe.targetId in trackedIds &&
                            keyframe.frameIndex in startFrame..endFrame &&
                            keyframe.source == "AUTO" && !keyframe.locked
                    }
                ) { keyframes, point ->
                    val existing = keyframes.firstOrNull { it.targetId == point.id && it.frameIndex == startFrame }
                    if (existing?.source == "MANUAL" || existing?.locked == true) keyframes
                    else (keyframes.filterNot { it.targetId == point.id && it.frameIndex == startFrame } +
                        EditorKeyframe(
                            id = existing?.id ?: "kf-seed-${point.id}-$startFrame",
                            frameIndex = startFrame, targetId = point.id, targetType = "MOTION_POINT",
                            values = listOf(point.x, point.y), source = "MANUAL"
                        ))
                }
            )
        }
        motionTrackingJob = viewModelScope.launch {
            var decoder: SequentialVideoFrameDecoder? = null
            var engine: MotionTrackingEngine? = null
            var previousPreviewBitmap: Bitmap? = null
            try {
                check(OpenCvRuntime.ensureLoaded()) { "OpenCV could not be initialized on this device." }
                engine = OpenCvMotionTrackingEngine(useColmapRecovery = useColmapRecovery)
                val firstBitmap = if (videoUri != null) {
                    decoder = withContext(Dispatchers.IO) {
                        SequentialVideoFrameDecoder(appContext, videoUri, sourceVideoRotation, sourceVideoTrackingScale)
                    }
                    var frame: Bitmap? = null
                    for (index in 0..startFrame) {
                        frame?.recycle()
                        frame = withContext(Dispatchers.IO) { decoder!!.nextFrame() }
                            ?: error("Video ended before the selected tracking frame.")
                    }
                    frame
                } else {
                    withContext(Dispatchers.IO) {
                        decodeSampled(frameUris[startFrame], maxDecodeDimension, Bitmap.Config.ARGB_8888)
                    }
                } ?: error("Unable to decode the selected tracking frame.")
                val firstGray = bitmapToGrayMat(firstBitmap)
                firstBitmap.recycle()
                require(points.all { it.x < firstGray.cols() && it.y < firstGray.rows() }) {
                    "A selected point falls outside the tracking frame. Clear the points and select them again."
                }
                engine.initialize(firstGray, points, startFrame)
                firstGray.release()

                for (frameIndex in startFrame + 1..endFrame) {
                    currentCoroutineContext().ensureActive()
                    if (runId != motionTrackingRunId) throw CancellationException("Motion Tracking run was superseded.")
                    if (generation != sequenceGeneration) throw CancellationException("Footage changed while Motion Tracking was running.")
                    val bitmap = if (decoder != null) {
                        withContext(Dispatchers.IO) { decoder!!.nextFrame() }
                    } else {
                        withContext(Dispatchers.IO) {
                            decodeSampled(frameUris[frameIndex], maxDecodeDimension, Bitmap.Config.ARGB_8888)
                        }
                    } ?: error("Unable to decode frame ${frameIndex + 1}.")
                    val gray = bitmapToGrayMat(bitmap)
                    try {
                        val result = engine.trackNext(gray, frameIndex)
                        if (runId != motionTrackingRunId) throw CancellationException("Motion Tracking run was superseded.")
                        val oldPreview = previousPreviewBitmap
                        previousPreviewBitmap = bitmap
                        _uiState.update { state ->
                            if (runId != motionTrackingRunId) state else state.copy(
                                playback = state.playback.copy(currentFrame = frameIndex),
                                currentBitmap = bitmap,
                                isLoadingFrame = false,
                                motionObservationsByFrame = MotionTrackHistory.mergeFrame(
                                    state.motionObservationsByFrame, trackedIds, frameIndex, result.observations
                                ),
                                editorKeyframes = result.observations.fold(state.editorKeyframes) { keyframes, observation ->
                                    if (observation.status != MotionTrackStatus.TRACKED) keyframes else {
                                        val existing = keyframes.firstOrNull {
                                            it.targetId == observation.pointId && it.frameIndex == frameIndex
                                        }
                                        if (existing?.source == "MANUAL" || existing?.locked == true) keyframes
                                        else (keyframes.filterNot {
                                            it.targetId == observation.pointId && it.frameIndex == frameIndex
                                        } + EditorKeyframe(
                                            id = existing?.id ?: "kf-auto-${observation.pointId}-$frameIndex",
                                            frameIndex = frameIndex, targetId = observation.pointId,
                                            targetType = "MOTION_POINT", values = listOf(observation.x, observation.y),
                                            source = "AUTO", confidence = observation.confidence.coerceIn(0f, 1f)
                                        )).sortedBy { it.frameIndex }
                                    }
                                },
                                motionTrackingProgress = (frameIndex - startFrame).toFloat() /
                                    (endFrame - startFrame).coerceAtLeast(1)
                            )
                        }
                        // Keep the playback controller aligned with frames presented by tracking.
                        playbackController.synchronizeFrame(frameIndex)
                        // Give Compose a chance to draw the new preview before releasing
                        // the previous decoded frame; retain only one preview bitmap.
                        delay(24)
                        if (oldPreview != null && oldPreview !== bitmap && !oldPreview.isRecycled) {
                            oldPreview.recycle()
                        }
                    } catch (failure: Throwable) {
                        if (previousPreviewBitmap !== bitmap && !bitmap.isRecycled) bitmap.recycle()
                        throw failure
                    } finally { gray.release() }
                }
                if (runId == motionTrackingRunId) {
                    // A manually placed endpoint keyframe is an anchor, not just a
                    // display hint. Distribute tracking drift across this interval so
                    // the existing tracker lands on the user's endpoint correction.
                    if (pointId != null) {
                        val manualEndKey = initial.editorKeyframes.lastOrNull {
                            it.targetType == "MOTION_POINT" &&
                                it.targetId == pointId &&
                                it.frameIndex == endFrame &&
                                (it.source.equals("MANUAL", ignoreCase = true) || it.locked) &&
                                it.values.size >= 2
                        }
                        val trackedEnd = _uiState.value.motionObservationsByFrame[endFrame]
                            ?.firstOrNull { it.pointId == pointId && it.status == MotionTrackStatus.TRACKED }
                        if (manualEndKey != null && trackedEnd != null && endFrame > startFrame) {
                            val deltaX = manualEndKey.values[0] - trackedEnd.x
                            val deltaY = manualEndKey.values[1] - trackedEnd.y
                            _uiState.update { current ->
                                val correctedHistory = current.motionObservationsByFrame.mapValues { (frame, observations) ->
                                    if (frame !in startFrame..endFrame) observations
                                    else {
                                        val t = (frame - startFrame).toFloat() / (endFrame - startFrame).toFloat()
                                        observations.map { observation ->
                                            if (observation.pointId == pointId && observation.status == MotionTrackStatus.TRACKED) {
                                                observation.copy(x = observation.x + deltaX * t, y = observation.y + deltaY * t)
                                            } else observation
                                        }
                                    }
                                }
                                val correctedKeyframes = current.editorKeyframes.map { keyframe ->
                                    if (keyframe.targetType == "MOTION_POINT" &&
                                        keyframe.targetId == pointId &&
                                        keyframe.frameIndex in startFrame..endFrame &&
                                        keyframe.source.equals("AUTO", ignoreCase = true) &&
                                        keyframe.values.size >= 2
                                    ) {
                                        val t = (keyframe.frameIndex - startFrame).toFloat() / (endFrame - startFrame).toFloat()
                                        keyframe.copy(values = listOf(
                                            keyframe.values[0] + deltaX * t,
                                            keyframe.values[1] + deltaY * t
                                        ))
                                    } else keyframe
                                }
                                current.copy(
                                    motionObservationsByFrame = correctedHistory,
                                    editorKeyframes = correctedKeyframes
                                )
                            }
                        }
                    }
                    _uiState.update { it.copy(motionTrackingProgress = 1f, lastCompletedTrackingMode = "Motion Tracking") }
                    persistEditorTrackingResults()?.join()
                    _uiState.update { if (runId == motionTrackingRunId) it.copy(isMotionTracking = false) else it }
                }
            } catch (cancelled: CancellationException) {
                if (runId == motionTrackingRunId) _uiState.update { it.copy(isMotionTracking = false) }
                throw cancelled
            } catch (failure: Throwable) {
                if (runId == motionTrackingRunId) _uiState.update { it.copy(isMotionTracking = false,
                    motionTrackingError = failure.message ?: "Motion Tracking failed.") }
            } finally {
                engine?.close()
                decoder?.close()
                if (runId == motionTrackingRunId) motionTrackingJob = null
            }
        }
    }

    fun cancelMotionAutoTrack() {
        motionTrackingRunId++
        motionTrackingJob?.cancel()
        motionTrackingJob = null
        _uiState.update { it.copy(isMotionTracking = false) }
    }

    private fun bitmapToGrayMat(bitmap: Bitmap): Mat {
        val rgba = Mat()
        val gray = Mat()
        try {
            Utils.bitmapToMat(bitmap, rgba)
            when (rgba.channels()) {
                1 -> rgba.copyTo(gray)
                3 -> Imgproc.cvtColor(rgba, gray, Imgproc.COLOR_BGR2GRAY)
                4 -> Imgproc.cvtColor(rgba, gray, Imgproc.COLOR_RGBA2GRAY)
                else -> error("Unsupported frame pixel format for Motion Tracking.")
            }
            return gray
        } catch (failure: Throwable) {
            gray.release()
            throw failure
        } finally { rgba.release() }
    }

    fun setPlanarDraftPoints(points: List<PlanarPoint>, historyGroup: String = "planar_draft") {
        if (_uiState.value.planarDraftPoints == points) return
        recordEditorHistory(historyGroup)
        _uiState.update { it.copy(
            planarDraftPoints = points,
            planarTrackingProgress = 0f,
            lastCompletedTrackingMode = null,
            planarTrackingError = null
        ) }
    }

    fun setPlanarManualPoints(points: List<PlanarPoint>, historyGroup: String = "planar_manual") {
        if (_uiState.value.planarManualPoints == points) return
        recordEditorHistory(historyGroup)
        _uiState.update { it.copy(
            planarManualPoints = points,
            planarTrackingProgress = 0f,
            lastCompletedTrackingMode = null,
            planarTrackingError = null
        ) }
    }

    /**
     * Resolves the editable Circle Search collection from one authoritative source.
     * A completed track's current-frame boundary is the best starting point; after
     * the first edit, planarManualPoints owns the collection until tracking restarts.
     */
    private fun resolveEditablePlanarPoints(state: ViewerUiState, frameIndex: Int): List<PlanarPoint> {
        return PlanarTrackDisplayResolver.resolve(
            frameIndex = frameIndex,
            frameBoundaries = state.planarBoundariesByFrame,
            keyframes = state.editorKeyframes,
            manualSeedPoints = state.planarManualPoints
        )
    }

    /**
     * Appends a Circle Search seed against the latest ViewModel state. Doing the
     * append here (rather than in a Compose callback's captured list) prevents rapid
     * taps from replacing the previous point with the newest one.
     */
    @Synchronized
    fun appendPlanarManualPoint(
        point: PlanarPoint,
        frameIndex: Int,
        minimumSeparationPx: Double = 6.0
    ): Boolean {
        if (frameIndex < 0 || !point.x.isFinite() || !point.y.isFinite()) return false
        val beforePoints = resolveEditablePlanarPoints(_uiState.value, frameIndex)
        if (beforePoints.any {
            kotlin.math.hypot(it.x - point.x, it.y - point.y) < minimumSeparationPx
        }) return false

        recordEditorHistory("planar_manual_add_${java.util.UUID.randomUUID()}")
        var appended = false
        _uiState.update { state ->
            val latestPoints = resolveEditablePlanarPoints(state, frameIndex)
            if (latestPoints.any {
                kotlin.math.hypot(it.x - point.x, it.y - point.y) < minimumSeparationPx
            }) {
                state
            } else {
                val updated = latestPoints + point
                appended = true
                val hasFrameBoundary = state.planarBoundariesByFrame[frameIndex]?.isNotEmpty() == true
                val hasSurfaceAnchor = hasFrameBoundary ||
                    PlanarTrackSeedResolver.resolve(
                        frameIndex, state.planarBoundariesByFrame, state.editorKeyframes, 1
                    )?.isNotEmpty() == true
                val boundaries = if (hasFrameBoundary) {
                    state.planarBoundariesByFrame.filterKeys { it < frameIndex } + (frameIndex to updated)
                } else state.planarBoundariesByFrame
                val keyframes = if (hasSurfaceAnchor) {
                    val existing = state.editorKeyframes.firstOrNull {
                        it.targetId == "planar-surface" && it.frameIndex == frameIndex
                    }
                    val keyframe = EditorKeyframe(
                        id = existing?.id ?: "kf-${java.util.UUID.randomUUID()}",
                        frameIndex = frameIndex,
                        targetId = "planar-surface",
                        targetType = "PLANAR_SURFACE",
                        values = updated.flatMap { listOf(it.x.toFloat(), it.y.toFloat()) },
                        source = "MANUAL",
                        locked = existing?.locked ?: false,
                        confidence = 1f
                    )
                    (state.editorKeyframes.filterNot {
                        it.targetId == "planar-surface" && it.frameIndex == frameIndex
                    } + keyframe).sortedBy { it.frameIndex }
                } else state.editorKeyframes
                state.copy(
                    planarManualPoints = updated,
                    planarBoundariesByFrame = boundaries,
                    editorKeyframes = keyframes,
                    planarTrackingProgress = 0f,
                    lastCompletedTrackingMode = null,
                    planarTrackingError = null
                )
            }
        }
        return appended
    }

    /** Updates a selected Circle Search point against the latest collection. */
    @Synchronized
    fun updatePlanarManualPoint(
        index: Int,
        point: PlanarPoint,
        frameIndex: Int,
        historyGroup: String
    ): List<PlanarPoint>? {
        if (frameIndex < 0 || !point.x.isFinite() || !point.y.isFinite()) return null
        val beforePoints = resolveEditablePlanarPoints(_uiState.value, frameIndex)
        if (index !in beforePoints.indices) return null
        if (beforePoints[index] == point) return beforePoints
        recordEditorHistory(historyGroup)
        var result: List<PlanarPoint>? = null
        _uiState.update { state ->
            val latest = resolveEditablePlanarPoints(state, frameIndex)
            if (index !in latest.indices) {
                state
            } else {
                val updated = latest.toMutableList().also { it[index] = point }
                result = updated
                val hasFrameBoundary = state.planarBoundariesByFrame[frameIndex]?.isNotEmpty() == true
                val boundaries = if (hasFrameBoundary) {
                    state.planarBoundariesByFrame.filterKeys { it < frameIndex } + (frameIndex to updated)
                } else state.planarBoundariesByFrame
                state.copy(
                    planarManualPoints = updated,
                    planarBoundariesByFrame = boundaries,
                    planarTrackingProgress = 0f,
                    lastCompletedTrackingMode = null,
                    planarTrackingError = null
                )
            }
        }
        return result
    }

    fun setPlanarBoundaryAtFrame(frameIndex: Int, points: List<PlanarPoint>, historyGroup: String) {
        if (frameIndex < 0 || points.isEmpty()) return
        val current = _uiState.value.planarBoundariesByFrame[frameIndex]
        if (current == points) return
        recordEditorHistory(historyGroup)
        _uiState.update { state ->
            // A manual correction is a new tracking anchor. Keep the valid history
            // before it, replace this frame, and discard only stale future samples.
            val retainedHistory = state.planarBoundariesByFrame.filterKeys { it < frameIndex }
            state.copy(
                planarDraftPoints = points,
                planarBoundariesByFrame = retainedHistory + (frameIndex to points),
                planarTrackingProgress = 0f,
                lastCompletedTrackingMode = null,
                planarTrackingError = null
            )
        }
    }

    fun removePlanarPoint(index: Int, pointKind: String) {
        val current = _uiState.value
        val frame = current.playback.currentFrame
        val framePoints = current.planarBoundariesByFrame[frame]?.takeIf { it.isNotEmpty() }
        val resolvedCurrentPoints = PlanarTrackSeedResolver.resolve(
            frameIndex = frame,
            frameBoundaries = current.planarBoundariesByFrame,
            keyframes = current.editorKeyframes,
            minimumPointCount = if (pointKind == "manual") 1 else 3
        )
        val source = if (pointKind == "manual") {
            resolveEditablePlanarPoints(current, frame)
        } else {
            resolvedCurrentPoints ?: framePoints ?: current.planarDraftPoints
        }
        if (index !in source.indices) return
        val updated = source.filterIndexed { pointIndex, _ -> pointIndex != index }
        recordEditorHistory("planar_point_delete_${java.util.UUID.randomUUID()}")
        _uiState.update { state ->
            state.copy(
                planarManualPoints = if (pointKind == "manual") updated else state.planarManualPoints,
                planarDraftPoints = if (pointKind == "boundary") updated else state.planarDraftPoints,
                planarBoundariesByFrame = state.planarBoundariesByFrame.mapValues { (_, points) ->
                    points.filterIndexed { pointIndex, _ -> pointIndex != index }
                },
                editorKeyframes = state.editorKeyframes.map { keyframe ->
                    if (keyframe.targetType == "PLANAR_SURFACE" &&
                        keyframe.targetId == "planar-surface" &&
                        keyframe.values.size >= (index + 1) * 2
                    ) {
                        keyframe.copy(values = keyframe.values.chunked(2)
                            .filterIndexed { pointIndex, _ -> pointIndex != index }
                            .flatten())
                    } else keyframe
                },
                planarTrackingProgress = 0f,
                lastCompletedTrackingMode = null,
                planarTrackingError = null
            )
        }
        persistEditorTrackingResults()
    }

    fun setPlanarObjectTransform(xDp: Float, yDp: Float, rotationX: Float, rotationY: Float) {
        if (!xDp.isFinite() || !yDp.isFinite() || !rotationX.isFinite() || !rotationY.isFinite()) return
        val state = _uiState.value
        if (state.planarObjectOffsetXDp == xDp && state.planarObjectOffsetYDp == yDp &&
            state.planarObjectRotationX == rotationX && state.planarObjectRotationY == rotationY) return
        recordEditorHistory("planar_object_transform")
        _uiState.update { it.copy(planarObjectOffsetXDp = xDp, planarObjectOffsetYDp = yDp,
            planarObjectRotationX = rotationX, planarObjectRotationY = rotationY) }
    }

    fun addEditorKeyframe(targetId: String, targetType: String, values: List<Float>, source: String = "MANUAL") {
        val state = _uiState.value
        if (targetId.isBlank() || values.isEmpty() || values.any { !it.isFinite() }) return
        val frame = state.playback.currentFrame
        val existing = state.editorKeyframes.firstOrNull { it.targetId == targetId && it.frameIndex == frame }
        if (existing?.values == values && existing.source == source) return
        recordEditorHistory("editor_keyframe_${targetId}_$frame")
        val keyframe = EditorKeyframe(
            id = existing?.id ?: "kf-${java.util.UUID.randomUUID()}",
            frameIndex = frame, targetId = targetId, targetType = targetType,
            values = values.toList(), source = source, locked = existing?.locked ?: false,
            confidence = if (source == "MANUAL") 1f else existing?.confidence ?: 1f
        )
        _uiState.update { current ->
            current.copy(editorKeyframes = (current.editorKeyframes.filterNot {
                it.targetId == targetId && it.frameIndex == frame
            } + keyframe).sortedWith(compareBy<EditorKeyframe> { it.frameIndex }.thenBy { it.targetId }))
        }
        persistEditorTrackingResults()
    }

    fun removeEditorKeyframe(id: String) {
        if (_uiState.value.editorKeyframes.none { it.id == id }) return
        recordEditorHistory("editor_keyframe_remove")
        _uiState.update { it.copy(editorKeyframes = it.editorKeyframes.filterNot { keyframe -> keyframe.id == id }) }
        persistEditorTrackingResults()
    }

    fun setEditorKeyframeLocked(id: String, locked: Boolean) {
        val state = _uiState.value
        val keyframe = state.editorKeyframes.firstOrNull { it.id == id } ?: return
        if (keyframe.locked == locked) return
        recordEditorHistory("editor_keyframe_lock_$id")
        _uiState.update { current ->
            current.copy(editorKeyframes = current.editorKeyframes.map { if (it.id == id) it.copy(locked = locked) else it })
        }
        persistEditorTrackingResults()
    }

    fun updateOverlaySettings(historyGroup: String, transform: (ViewerOverlaySettings) -> ViewerOverlaySettings) {
        val current = _uiState.value.overlaySettings
        val updated = transform(current)
        if (updated == current) return
        recordEditorHistory("overlay_$historyGroup")
        _uiState.update { it.copy(overlaySettings = updated) }
    }

    fun setPlanarTrackingError(message: String) {
        _uiState.update { it.copy(planarTrackingError = message) }
    }

    fun clearPlanarSurface() {
        planarTrackingRunId++
        planarTrackingJob?.cancel()
        planarTrackingJob = null
        _uiState.update { it.copy(
            isPlanarTracking = false,
            planarTrackingProgress = 0f,
            planarTrackingError = null,
            planarBoundariesByFrame = emptyMap()
        ) }
    }

    fun startPlanarAutoTrack(
        surface: PlanarSurface?,
        mode: PlanarTrackingMode,
        manualPoints: List<PlanarPoint> = emptyList(),
        manualSearchRadiusPx: Float = 36f,
        endFrameInclusive: Int = Int.MAX_VALUE,
        startFrameOverride: Int? = null,
        publishPreviewFrames: Boolean = true
    ) {
        val initial = _uiState.value
        if (initial.isPlanarTracking || initial.isMotionTracking || initial.isAutoTracking) {
            _uiState.update {
                it.copy(planarTrackingError = "Another tracker is already running. Finish or cancel it before starting Planar Tracking.")
            }
            return
        }
        // Interval recovery can decode from an earlier manual anchor while keeping
        // the user's visible preview/playhead on the corrected frame.
        val startFrame = (startFrameOverride ?: initial.playback.currentFrame)
            .coerceIn(0, (initial.playback.frameCount - 1).coerceAtLeast(0))
        val totalFrames = initial.playback.frameCount
        val projectEndFrame = initial.playback.trimEndFrame.takeIf { it >= 0 } ?: (totalFrames - 1)
        val trimEndFrame = if (endFrameInclusive == Int.MAX_VALUE) projectEndFrame
            else endFrameInclusive.coerceAtMost(projectEndFrame)
        if (trimEndFrame <= startFrame) {
            _uiState.update { it.copy(planarTrackingError = "The keyframe interval must end after the current frame.") }
            return
        }
        if (initial.currentBitmap == null) {
            _uiState.update { it.copy(planarTrackingError = "Wait for the current frame to finish loading.") }
            return
        }
        val pointBasedMode = surface == null
        val resolvedKeyframeSeed = PlanarTrackSeedResolver.resolve(
            frameIndex = startFrame,
            frameBoundaries = initial.planarBoundariesByFrame,
            keyframes = initial.editorKeyframes,
            minimumPointCount = if (pointBasedMode) 4 else 3
        )
        val effectiveManualPoints = if (pointBasedMode) {
            // The live editable list is authoritative. A stale boundary/keyframe
            // from an earlier run must never replace the points currently visible
            // in Circle Search.
            manualPoints.takeIf { it.isNotEmpty() } ?: resolvedKeyframeSeed.orEmpty()
        } else emptyList()
        val effectiveSurface = if (pointBasedMode) null else {
            val authoritativeBoundary = resolvedKeyframeSeed ?: surface?.boundary
            authoritativeBoundary?.let { points -> runCatching { PlanarSurface(points) }.getOrNull() }
        }
        if (pointBasedMode && effectiveManualPoints.distinct().size < 4) {
            _uiState.update { it.copy(planarTrackingError = "Add at least four valid Circle Search points on the current frame.") }
            return
        }
        if (!pointBasedMode && effectiveSurface == null) {
            _uiState.update { it.copy(planarTrackingError = "The current planar keyframe or selection is invalid. Check the surface points and try again.") }
            return
        }
        playbackController.pause()
        planarTrackingJob?.cancel()
        val runId = ++planarTrackingRunId
        val videoUri = sourceVideoUri
        val generation = sequenceGeneration
        val variant = if (mode == PlanarTrackingMode.OPENCV_COLMAP_SIFT) {
            PlanarTrackingVariant.OPENCV_COLMAP
        } else {
            PlanarTrackingVariant.OPENCV_ONLY
        }
        val region = effectiveSurface?.let { selected -> SurfaceRegion(selected.boundary.map { SurfaceFeaturePoint(it.x, it.y) }) }
        val manualSeeds = effectiveManualPoints.map { SurfaceFeaturePoint(it.x, it.y) }
        val initialTrackedPoints = if (pointBasedMode) effectiveManualPoints.distinct() else requireNotNull(effectiveSurface).boundary
        recordEditorHistory("planar_tracking_${java.util.UUID.randomUUID()}")
        _uiState.update { state ->
            state.copy(
                isPlanarTracking = true,
                planarTrackingProgress = 0f,
                planarTrackingError = null,
                planarBoundariesByFrame = state.planarBoundariesByFrame
                    .filterKeys { it < startFrame || it > trimEndFrame } + (startFrame to initialTrackedPoints),
                editorKeyframes = run {
                    val retainedKeyframes = state.editorKeyframes.filterNot { keyframe ->
                        keyframe.targetType == "PLANAR_SURFACE" &&
                            keyframe.targetId == "planar-surface" &&
                            keyframe.frameIndex in startFrame..trimEndFrame &&
                            keyframe.source == "AUTO" && !keyframe.locked
                    }
                    val existing = retainedKeyframes.firstOrNull {
                        it.targetId == "planar-surface" && it.frameIndex == startFrame
                    }
                    if (existing?.source == "MANUAL" || existing?.locked == true) retainedKeyframes
                    else retainedKeyframes.filterNot {
                        it.targetId == "planar-surface" && it.frameIndex == startFrame
                    } + EditorKeyframe(
                        id = existing?.id ?: "kf-seed-planar-$startFrame",
                        frameIndex = startFrame, targetId = "planar-surface",
                        targetType = "PLANAR_SURFACE",
                        values = initialTrackedPoints.flatMap { listOf(it.x.toFloat(), it.y.toFloat()) },
                        source = "MANUAL"
                    )
                }
            )
        }
        planarTrackingJob = viewModelScope.launch {
            var decoder: SequentialVideoFrameDecoder? = null
            var engine: MultiFeaturePlanarTracker? = null
            var pointEngine: PointBasedPlanarTracker? = null
            var previousPreview: Bitmap? = null
            try {
                check(OpenCvRuntime.ensureLoaded()) { "OpenCV could not be initialized on this device." }
                if (pointBasedMode) pointEngine = PointBasedPlanarTracker(
                    searchRadiusPx = manualSearchRadiusPx.coerceIn(12f, 240f),
                    useColmapRecovery = mode == PlanarTrackingMode.OPENCV_COLMAP_SIFT
                )
                else engine = MultiFeaturePlanarTracker(
                    maximumFeatures = if (videoUri != null) 140 else 180,
                    variant = variant
                )
                val firstBitmap = if (videoUri != null) {
                    decoder = withContext(Dispatchers.IO) {
                        SequentialVideoFrameDecoder(appContext, videoUri, sourceVideoRotation, planarVideoTrackingScale)
                    }
                    var decoded: Bitmap? = null
                    for (index in 0..startFrame) {
                        decoded?.recycle()
                        decoded = withContext(Dispatchers.IO) { decoder!!.nextFrame() }
                            ?: error("Video ended before the selected Planar Tracking frame.")
                    }
                    decoded
                } else {
                    withContext(Dispatchers.IO) {
                        decodeSampled(frameUris[startFrame], maxDecodeDimension, Bitmap.Config.ARGB_8888)
                    }
                } ?: error("Unable to decode the selected Planar Tracking frame.")
                val firstGray = bitmapToGrayMat(firstBitmap)
                try {
                    if (pointBasedMode) pointEngine!!.initialize(firstGray, effectiveManualPoints, startFrame)
                    else engine!!.initialize(firstGray, requireNotNull(region), manualSeeds, startFrame)
                } finally {
                    firstGray.release()
                    firstBitmap.recycle()
                }

                for (frameIndex in startFrame + 1..trimEndFrame) {
                    currentCoroutineContext().ensureActive()
                    if (runId != planarTrackingRunId) {
                        throw CancellationException("Planar Tracking run was superseded.")
                    }
                    if (generation != sequenceGeneration) {
                        throw CancellationException("Footage changed while Planar Tracking was running.")
                    }
                    val bitmap = if (decoder != null) {
                        withContext(Dispatchers.IO) { decoder!!.nextFrame() }
                    } else {
                        withContext(Dispatchers.IO) {
                            decodeSampled(frameUris[frameIndex], maxDecodeDimension, Bitmap.Config.ARGB_8888)
                        }
                    } ?: error("Unable to decode frame ${frameIndex + 1}.")
                    val gray = bitmapToGrayMat(bitmap)
                    try {
                        val trackedPoints: List<PlanarPoint>
                        val isTracked: Boolean
                        if (pointBasedMode) {
                            val result = pointEngine!!.trackNext(gray, frameIndex)
                            isTracked = result.tracked && (result.homography != null || result.trackedPoints.isNotEmpty())
                            val matrix = result.homography
                            trackedPoints = if (isTracked && matrix != null) {
                                initialTrackedPoints.map { point ->
                                    val denominator = matrix[6] * point.x + matrix[7] * point.y + matrix[8]
                                    if (!denominator.isFinite() || kotlin.math.abs(denominator) < 1e-12) {
                                        point
                                    } else {
                                        PlanarPoint(
                                            (matrix[0] * point.x + matrix[1] * point.y + matrix[2]) / denominator,
                                            (matrix[3] * point.x + matrix[4] * point.y + matrix[5]) / denominator
                                        )
                                    }
                                }
                            } else if (isTracked) {
                                result.trackedPoints
                            } else {
                                emptyList()
                            }
                        } else {
                            val result = engine!!.trackNext(gray, frameIndex)
                            trackedPoints = result.surface.vertices.map { PlanarPoint(it.x, it.y) }
                            isTracked = result.tracked
                        }
                        if (runId != planarTrackingRunId) {
                            throw CancellationException("Planar Tracking run was superseded.")
                        }
                        val oldPreview = if (publishPreviewFrames) previousPreview else null
                        if (publishPreviewFrames) previousPreview = bitmap
                        _uiState.update { state ->
                            if (runId != planarTrackingRunId) state else state.copy(
                                playback = if (publishPreviewFrames) state.playback.copy(currentFrame = frameIndex) else state.playback,
                                currentBitmap = if (publishPreviewFrames) bitmap else state.currentBitmap,
                                isLoadingFrame = if (publishPreviewFrames) false else state.isLoadingFrame,
                                // Only successful tracking results are restart seeds. A lost
                                // frame must not inherit the previous frame's coordinates, or a
                                // later restart will prefer that stale sample over the manual keyframe.
                                planarBoundariesByFrame = if (isTracked) {
                                    state.planarBoundariesByFrame + (frameIndex to trackedPoints)
                                } else {
                                    state.planarBoundariesByFrame - frameIndex
                                },
                                planarTrackingError = if (isTracked) null else state.planarTrackingError,
                                editorKeyframes = if (!isTracked) state.editorKeyframes else {
                                    val existing = state.editorKeyframes.firstOrNull {
                                        it.targetId == "planar-surface" && it.frameIndex == frameIndex
                                    }
                                    if (existing?.source == "MANUAL" || existing?.locked == true) state.editorKeyframes
                                    else (state.editorKeyframes.filterNot {
                                        it.targetId == "planar-surface" && it.frameIndex == frameIndex
                                    } + EditorKeyframe(
                                        id = existing?.id ?: "kf-auto-planar-$frameIndex",
                                        frameIndex = frameIndex, targetId = "planar-surface",
                                        targetType = "PLANAR_SURFACE",
                                        values = trackedPoints.flatMap { listOf(it.x.toFloat(), it.y.toFloat()) },
                                        source = "AUTO", confidence = 1f
                                    )).sortedBy { it.frameIndex }
                                },
                                planarTrackingProgress = (frameIndex - startFrame).toFloat() /
                                    (trimEndFrame - startFrame).coerceAtLeast(1)
                            )
                        }
                        // The tracker presents frames directly instead of using PlaybackController.
                        // Keep its internal playhead aligned so paused preview and the next Play
                        // action continue from the same frame without replaying from the seed.
                        if (publishPreviewFrames) playbackController.synchronizeFrame(frameIndex)
                        delay(24)
                        if (publishPreviewFrames) {
                            if (oldPreview != null && oldPreview !== bitmap && !oldPreview.isRecycled) oldPreview.recycle()
                        } else if (!bitmap.isRecycled) {
                            // Interval recovery is analysis-only: never flash the playhead
                            // back to the earlier anchor or replace the visible preview.
                            bitmap.recycle()
                        }
                        if (!isTracked && runId == planarTrackingRunId) {
                            _uiState.update { it.copy(planarTrackingError = if (pointBasedMode)
                                "Selected planar points were lost at frame ${frameIndex + 1}; no floating points are displayed."
                            else "Tracking confidence dropped at frame ${frameIndex + 1}; showing the last reliable surface position.") }
                        }
                    } catch (failure: Throwable) {
                        if (previousPreview !== bitmap && !bitmap.isRecycled) bitmap.recycle()
                        throw failure
                    } finally {
                        gray.release()
                    }
                }
                if (runId == planarTrackingRunId) {
                    // If this pass was bounded by a later manual keyframe, distribute
                    // endpoint drift across the tracked interval. This keeps the start
                    // fixed and makes the tracked surface land exactly on the user's
                    // correction without changing either tracking engine.
                    val manualEndKey = initial.editorKeyframes.lastOrNull {
                        it.targetType == "PLANAR_SURFACE" &&
                            it.targetId == "planar-surface" &&
                            it.frameIndex == trimEndFrame &&
                            (it.source.equals("MANUAL", ignoreCase = true) || it.locked)
                    }
                    val manualEndPoints = manualEndKey?.values
                        ?.takeIf { it.size >= 6 && it.size % 2 == 0 && it.all { value -> value.isFinite() } }
                        ?.chunked(2)?.map { PlanarPoint(it[0].toDouble(), it[1].toDouble()) }
                    val trackedEndPoints = _uiState.value.planarBoundariesByFrame[trimEndFrame]
                    if (!manualEndPoints.isNullOrEmpty() &&
                        trackedEndPoints != null &&
                        trackedEndPoints.size == manualEndPoints.size &&
                        trimEndFrame > startFrame
                    ) {
                        val corrections = manualEndPoints.indices.map { index ->
                            (manualEndPoints[index].x - trackedEndPoints[index].x) to
                                (manualEndPoints[index].y - trackedEndPoints[index].y)
                        }
                        _uiState.update { current ->
                            val correctedBoundaries = current.planarBoundariesByFrame.mapValues { (frame, points) ->
                                if (frame !in startFrame..trimEndFrame || points.size != corrections.size) points
                                else {
                                    val t = (frame - startFrame).toDouble() / (trimEndFrame - startFrame).toDouble()
                                    points.mapIndexed { index, point ->
                                        PlanarPoint(
                                            point.x + corrections[index].first * t,
                                            point.y + corrections[index].second * t
                                        )
                                    }
                                }
                            }
                            val correctedKeyframes = current.editorKeyframes.map { keyframe ->
                                val corrected = correctedBoundaries[keyframe.frameIndex]
                                if (keyframe.targetType == "PLANAR_SURFACE" &&
                                    keyframe.targetId == "planar-surface" &&
                                    keyframe.frameIndex in startFrame..trimEndFrame &&
                                    keyframe.source.equals("AUTO", ignoreCase = true) &&
                                    corrected != null && corrected.size == corrections.size
                                ) keyframe.copy(values = corrected.flatMap {
                                    listOf(it.x.toFloat(), it.y.toFloat())
                                }) else keyframe
                            }
                            current.copy(
                                planarBoundariesByFrame = correctedBoundaries,
                                editorKeyframes = correctedKeyframes
                            )
                        }
                    }
                    _uiState.update { it.copy(planarTrackingProgress = 1f, lastCompletedTrackingMode = "Planar Tracker") }
                    persistEditorTrackingResults()?.join()
                    _uiState.update { if (runId == planarTrackingRunId) it.copy(isPlanarTracking = false) else it }
                }
            } catch (cancelled: CancellationException) {
                if (runId == planarTrackingRunId) _uiState.update { it.copy(isPlanarTracking = false) }
                throw cancelled
            } catch (failure: Throwable) {
                if (runId == planarTrackingRunId) _uiState.update {
                    it.copy(
                        isPlanarTracking = false,
                        planarTrackingError = failure.message ?: "Planar Tracking failed."
                    )
                }
            } finally {
                engine?.close()
                decoder?.close()
                if (runId == planarTrackingRunId) planarTrackingJob = null
            }
        }
    }

    fun cancelPlanarAutoTrack() {
        planarTrackingRunId++
        planarTrackingJob?.cancel()
        planarTrackingJob = null
        _uiState.update { it.copy(isPlanarTracking = false) }
    }

    fun startAutoTrack() {
        val initial = _uiState.value
        if (initial.isAutoTracking || initial.isMotionTracking || initial.isPlanarTracking) {
            _uiState.update {
                it.copy(trackingError = "Another tracker is already running. Finish or cancel it before starting Camera Tracker.")
            }
            return
        }
        // Match the reference tracker's ~30 ms ingest gate: high-frame-rate footage
        // is sampled at roughly 33 tracking frames/second, then camera poses are
        // interpolated back to every original source frame by the engine.
        if (reconstructionEngine is TracketStyleCameraTrackingEngine) {
            val frameStep = kotlin.math.ceil(initial.playback.fps.coerceAtLeast(30.0) / 33.0)
                .toInt().coerceIn(1, 4)
            reconstructionEngine = TracketStyleCameraTrackingEngine(frameSamplingStep = frameStep)
        }
        trackingResumeSignal = CompletableDeferred(Unit)
        anchorProjectionContext = null
        val useOriginals = true
        val videoUri = sourceVideoUri
        if (videoUri == null && useOriginals && trackingFrameUris.size != frameUris.size) {
            _uiState.update { it.copy(trackingError = "Original source frames are unavailable for camera reconstruction. Reopen or relink the project footage.") }
            return
        }
        val sourceFrameCount = if (videoUri != null) sourceVideoFrameCount
            else if (useOriginals) trackingFrameUris.size else frameUris.size
        val trimStartFrame = initial.playback.trimStartFrame.coerceIn(0, (sourceFrameCount - 1).coerceAtLeast(0))
        val trimEndFrame = (initial.playback.trimEndFrame.takeIf { it >= 0 } ?: (sourceFrameCount - 1))
            .coerceIn(trimStartFrame, (sourceFrameCount - 1).coerceAtLeast(trimStartFrame))
        val totalFrames = trimEndFrame - trimStartFrame + 1
        if (totalFrames < 3) {
            _uiState.update { it.copy(trackingError = "Auto Track needs at least three frames.") }
            return
        }
        playbackController.pause()
        recordEditorHistory("camera_tracking_${java.util.UUID.randomUUID()}")
        // Stop optional preview-cache decoding while the reconstruction engine runs.
        if (videoUri != null) {
            videoProxyJob?.cancel()
            videoProxyJob = null
            _uiState.update { it.copy(proxyGenerationProgress = null) }
        }
        trackingJob?.cancel()
        _uiState.update {
            it.copy(
                isAutoTracking = true,
                trackingProgress = CameraTrackingProgress(0, totalFrames, "Preparing reduced-resolution tracking footage", 0f, 0, totalFrames),
                trackingError = null,
                trackingSummary = null,
                cameraSolveAvailable = false,
                cameraPoses = emptyList(),
                cameraLandmarks = emptyList(),
                trackingExportMessage = null,
                trackingPointsByFrame = emptyMap(),
                anchorSegmentsByFrame = emptyMap()
            )
        }
        val trackingProjectId = activeProjectId
        trackingJob = viewModelScope.launch {
            var intrinsics: Mat? = null
            var sequentialDecoder: SequentialVideoFrameDecoder? = null
            var firstTrackingFrame: Bitmap? = null
            var uris: List<Uri> = emptyList()
            var decodeLimit = maxDecodeDimension
            try {
                // Tracking owns its own decoder and never waits for editor preview
                // proxy generation. Import/playback cache work cannot feed the solver.
                if (videoUri != null) {
                    _uiState.update {
                        it.copy(trackingProgress = CameraTrackingProgress(0, totalFrames, "Opening tracking decoder", 0.01f, 0, totalFrames))
                    }
                    uris = emptyList()
                } else {
                    uris = (if (useOriginals) trackingFrameUris else frameUris).toList()
                }
                decodeLimit = maxDecodeDimension
                check(OpenCvRuntime.ensureLoaded()) { "OpenCV could not be initialized on this device." }
                val dimensions = if (videoUri != null && uris.isEmpty()) {
                    sequentialDecoder = withContext(Dispatchers.IO) {
                        SequentialVideoFrameDecoder(appContext, videoUri, sourceVideoRotation, sourceVideoTrackingScale)
                    }
                    firstTrackingFrame = withContext(Dispatchers.IO) {
                        var selected: Bitmap? = null
                        repeat(trimStartFrame + 1) {
                            selected?.recycle()
                            selected = sequentialDecoder!!.nextFrame()
                                ?: error("Video ended before the selected trimmed frame.")
                        }
                        selected ?: error("Unable to decode the first trimmed video frame for tracking.")
                    }
                    firstTrackingFrame!!.width to firstTrackingFrame!!.height
                } else {
                    withContext(Dispatchers.IO) {
                        val bitmap = decodeSampled(uris[trimStartFrame], decodeLimit, Bitmap.Config.ARGB_8888)
                        try { bitmap.width to bitmap.height } finally { bitmap.recycle() }
                    }
                }
                if (videoUri != null && uris.isNotEmpty() && uris.size != sourceFrameCount) {
                    error("The tracking proxy sequence is incomplete; no frames were skipped.")
                }
                val width = dimensions.first
                val height = dimensions.second
                require(width > 0 && height > 0) { "The first frame has invalid dimensions." }
                // Approximate intrinsics until focal length calibration/EXIF support is added.
                val focal = max(width, height) * 0.9
                val cameraMatrix = Mat.eye(3, 3, CvType.CV_64F)
                intrinsics = cameraMatrix
                cameraMatrix.put(0, 0, focal, 0.0, (width - 1) * 0.5, 0.0, focal, (height - 1) * 0.5, 0.0, 0.0, 1.0)
                val rawResult = reconstructionEngine.solve(
                    frameCount = totalFrames,
                    cameraMatrix = cameraMatrix,
                    frameProvider = { index ->
                        withContext(Dispatchers.IO) {
                            val bitmap = if (sequentialDecoder != null) {
                                if (index == 0) {
                                    firstTrackingFrame.also { firstTrackingFrame = null }
                                        ?: error("Video decoder ended before frame 1.")
                                } else {
                                    sequentialDecoder!!.nextFrame()
                                        ?: error("Video decoder ended before frame " + (index + 1) + ".")
                                }
                            } else {
                                decodeSampled(uris[trimStartFrame + index], decodeLimit, Bitmap.Config.ARGB_8888)
                            }
                            val mat = Mat()
                            try { Utils.bitmapToMat(bitmap, mat); mat }
                            catch (failure: Throwable) { mat.release(); throw failure }
                            finally { bitmap.recycle() }
                        }
                    },
                    onProgress = { progress ->
                        // Pause at solver progress checkpoints; the in-memory solve state
                        // remains alive while the user lets the device cool down.
                        trackingResumeSignal.await()
                        _uiState.update { it.copy(trackingProgress = progress) }
                    }
                )
                val result = rawResult.copy(
                    poses = rawResult.poses.map { it.copy(frameIndex = it.frameIndex + trimStartFrame) },
                    diagnostics = rawResult.diagnostics.map { it.copy(frameIndex = it.frameIndex + trimStartFrame) },
                    featureTracks = rawResult.featureTracks.map { track ->
                        track.copy(observations = track.observations.map { it.copy(frameIndex = it.frameIndex + trimStartFrame) })
                    },
                    overlayFeatureTracks = rawResult.overlayFeatureTracks.map { track ->
                        track.copy(observations = track.observations.map { it.copy(frameIndex = it.frameIndex + trimStartFrame) })
                    },
                    initialPairFrames = rawResult.initialPairFrames?.let { (first, second) ->
                        (first + trimStartFrame) to (second + trimStartFrame)
                    },
                    globalRotationsByFrame = rawResult.globalRotationsByFrame.mapKeys { it.key + trimStartFrame },
                    globalCovisibilityClusterIdByFrame = rawResult.globalCovisibilityClusterIdByFrame.mapKeys { it.key + trimStartFrame },
                    globalCovisibilityInvalidatedPairWeights = rawResult.globalCovisibilityInvalidatedPairWeights.mapKeys { (pair, _) ->
                        (pair.first + trimStartFrame) to (pair.second + trimStartFrame)
                    }
                )
                // The overlay uses all verified 2D tracks, while featureTracks remains
                // the landmark-backed reconstruction map used by solver invariants.
                val overlayTracks = result.overlayFeatureTracks.ifEmpty { result.featureTracks }
                val pointsByFrame = overlayTracks.asSequence()
                    .filter { it.observations.size >= 2 }
                    .flatMap { it.observations.asSequence() }
                    .filter { observation ->
                        observation.frameIndex in trimStartFrame..trimEndFrame &&
                            observation.x.isFinite() && observation.y.isFinite()
                    }
                    .groupBy { it.frameIndex }
                    .mapValues { (_, observations) ->
                        if (observations.size <= MAX_TRACKING_OVERLAY_POINTS) observations
                        else observations.filterIndexed { index, _ ->
                            index % ((observations.size + MAX_TRACKING_OVERLAY_POINTS - 1) / MAX_TRACKING_OVERLAY_POINTS) == 0
                        }.take(MAX_TRACKING_OVERLAY_POINTS)
                    }
                val anchorContext = TrackingAnchorProjector.createContext(
                    landmarks = result.landmarks,
                    poses = result.poses,
                    cameraMatrix = cameraMatrix,
                    imageWidth = width,
                    imageHeight = height
                )
                anchorProjectionContext = anchorContext
                val defaultAnchor = anchorContext?.defaultPosition ?: AnchorWorldPosition(0.0, 0.0, 0.0)
                val defaultAxisLength = anchorContext?.recommendedAxisLength ?: 0.1
                val anchorSegments = anchorContext?.let {
                    TrackingAnchorProjector.project(it, defaultAnchor, defaultAxisLength)
                }.orEmpty()
                val completedSummary = CameraTrackingSummary(
                    result.registeredCameraCount,
                    result.processedFrames,
                    result.landmarks.size,
                    result.inlierRatio,
                    result.initialPairFrames,
                    result.landmarks.map { it.meanReprojectionErrorPx }
                        .filter { it.isFinite() }.average().takeIf { it.isFinite() } ?: 0.0,
                    result.globalPositioningApplied,
                    result.globalPositioningInitialCost,
                    result.globalPositioningFinalCost,
                    result.globalPositioningIterations,
                    result.globalPositioningStatus,
                    result.viewGraphEdgeCount,
                    result.viewGraphAcceptedEdgeCount,
                    result.globalRotationIterations
                )
                val completedState = _uiState.value.copy(
                    isAutoTracking = false,
                        isTrackingPaused = false,
                        trackingProgress = CameraTrackingProgress(totalFrames, totalFrames, "Camera solve complete", 1f, totalFrames, totalFrames),
                        trackingSummary = completedSummary,
                        cameraSolveAvailable = false,
                        cameraPoses = result.poses,
                        cameraLandmarks = result.landmarks,
                        cameraIntrinsics = result.effectiveCameraIntrinsics,
                        trackingExportMessage = null,
                        trackingPointsByFrame = pointsByFrame,
                        anchorSegmentsByFrame = anchorSegments,
                        anchorPositionX = defaultAnchor.x,
                        anchorPositionY = defaultAnchor.y,
                        anchorPositionZ = defaultAnchor.z,
                        defaultAnchorX = defaultAnchor.x,
                        defaultAnchorY = defaultAnchor.y,
                        defaultAnchorZ = defaultAnchor.z,
                        anchorAxisLength = defaultAxisLength,
                        trackingError = if (result.registeredCameraCount < 3) "Only ${result.registeredCameraCount} cameras registered. The solve may be incomplete; try footage with stronger parallax." else null
                )
                if (trackingProjectId.isNotBlank()) {
                    withContext(NonCancellable + Dispatchers.IO) {
                        TrackingResultStore.save(
                            appContext, trackingProjectId,
                            TrackingResultStore.Snapshot(
                                pointsByFrame = pointsByFrame,
                                anchorSegmentsByFrame = anchorSegments,
                                summary = completedSummary,
                                cameraSolveResult = result,
                                anchorX = defaultAnchor.x,
                                anchorY = defaultAnchor.y,
                                anchorZ = defaultAnchor.z,
                                defaultAnchorX = defaultAnchor.x,
                                defaultAnchorY = defaultAnchor.y,
                                defaultAnchorZ = defaultAnchor.z,
                                anchorAxisLength = defaultAxisLength
                            )
                        )
                    }
                }
                _uiState.value = completedState
                if (trackingProjectId.isNotBlank() && activeProjectId == trackingProjectId) {
                    _uiState.update { it.copy(cameraSolveAvailable = true) }
                }
                // The viewer initially opens on frame 0, which can be before the
                // selected initialization pair. Jump to the frame with the densest
                // verified observations so the user sees the solved feature overlay.
                val firstVisibleTrackFrame = pointsByFrame.maxByOrNull { it.value.size }?.key
                if (firstVisibleTrackFrame != null) seekTo(firstVisibleTrackFrame)
            } catch (cancelled: CancellationException) {
                _uiState.update { it.copy(isAutoTracking = false, isTrackingPaused = false) }
                throw cancelled
            } catch (failure: Throwable) {
                _uiState.update { it.copy(isAutoTracking = false, isTrackingPaused = false, trackingError = failure.message ?: "Camera tracking failed.") }
            } finally {
                firstTrackingFrame?.recycle()
                sequentialDecoder?.close()
                intrinsics?.release()
                trackingJob = null
            }
        }
    }

    fun pauseAutoTrack() {
        if (!_uiState.value.isAutoTracking || _uiState.value.isTrackingPaused) return
        if (trackingResumeSignal.isCompleted) trackingResumeSignal = CompletableDeferred()
        _uiState.update { it.copy(isTrackingPaused = true) }
    }

    fun resumeAutoTrack() {
        trackingResumeSignal.complete(Unit)
        _uiState.update { it.copy(isTrackingPaused = false) }
    }

    fun cancelAutoTrack() {
        resumeAutoTrack()
        trackingJob?.cancel()
    }

    /**
     * Requests a modest set of evenly spaced preview thumbnails.
     * These are visual landmarks, not a frame-by-frame strip.
     */
    fun ensureThumbnails(count: Int) {
        if (frameUris.isEmpty() || count <= 0) return

        val targetCount = count.coerceIn(8, 48)
        if (targetCount == thumbnailCount) return

        thumbnailCount = targetCount
        thumbnailJob?.cancel()

        val generation = sequenceGeneration
        val uris = frameUris
        val indices = thumbnailIndices(uris.size, targetCount)

        thumbnailJob = viewModelScope.launch(Dispatchers.IO) {
            delay(250)

            for (index in indices) {
                if (generation != sequenceGeneration) return@launch
                if (_uiState.value.thumbnails.containsKey(index)) continue

                while (_uiState.value.playback.isPlaying) delay(250)

                val bitmap = runCatching {
                    decodeSemaphore.withPermit {
                        decodeSampled(
                            uri = uris[index],
                            maxDimension = THUMBNAIL_MAX_DIMENSION,
                            config = Bitmap.Config.RGB_565
                        )
                    }
                }.getOrNull() ?: continue

                if (generation != sequenceGeneration) return@launch

                _uiState.update {
                    it.copy(thumbnails = it.thumbnails + (index to bitmap))
                }
            }
        }
    }

    private fun showFrame(index: Int) {
        if (index !in 0 until _uiState.value.playback.frameCount) return

        wantedCenter = index
        requestJob?.cancel()
        // Timeline scrubbing can issue seeks faster than a GOP can be decoded.
        // Cancel stale video requests so the newest playhead position wins.
        if (sourceVideoUri != null) {
            inFlight.filterKeys { it != index }.values.forEach { it.cancel() }
        }

        val cached = bitmapCache.get(index)
        if (cached != null) {
            publish(index, cached)
            prefetchAround(index)
            return
        }

        _uiState.update {
            it.copy(
                playback = it.playback.copy(currentFrame = index),
                isLoadingFrame = true
            )
        }

        requestJob = viewModelScope.launch {
            try {
                val bitmap = awaitFrame(index)
                publish(index, bitmap)
                prefetchAround(index)
            } catch (e: CancellationException) {
                throw e
            } catch (t: Throwable) {
                reportError(index, t)
            }
        }
    }

    private suspend fun presentFrameForPlayback(index: Int) {
        if (index !in 0 until _uiState.value.playback.frameCount) return

        requestJob?.cancel()
        requestJob = null
        wantedCenter = index - 1
        if (sourceVideoUri != null) {
            // Keep upcoming sequential decode requests alive; only discard frames
            // that are already behind the playhead or far outside the read-ahead window.
            inFlight.filterKeys { it < index || it > index + 6 }.values.forEach { it.cancel() }
        }

        try {
            val bitmap =
                bitmapCache.get(index) ?: run {
                    _uiState.update { it.copy(isLoadingFrame = true) }
                    awaitFrame(index)
                }

            publish(index, bitmap)
        } catch (e: CancellationException) {
            throw e
        } catch (t: Throwable) {
            reportError(index, t)
        }
    }

    private fun publish(index: Int, bitmap: Bitmap) {
        _uiState.update {
            it.copy(
                playback = it.playback.copy(currentFrame = index),
                currentBitmap = bitmap,
                isLoadingFrame = false,
                errorMessage = null
            )
        }
    }

    private fun reportError(index: Int, t: Throwable) {
        _uiState.update {
            it.copy(
                playback = it.playback.copy(currentFrame = index),
                isLoadingFrame = false,
                errorMessage = "Frame ${index + 1}: ${t.message ?: "unable to load frame."}"
            )
        }
    }

    private suspend fun awaitFrame(index: Int): Bitmap {
        repeat(3) {
            bitmapCache.get(index)?.let { return it }

            try {
                return launchDecode(index).await()
            } catch (e: CancellationException) {
                currentCoroutineContext().ensureActive()
            }
        }

        throw IllegalStateException("Unable to decode frame.")
    }

    private fun launchDecode(index: Int): Deferred<Bitmap> {
        inFlight[index]?.let { existing ->
            if (!existing.isCancelled) return existing
        }

        val uris = frameUris

        val deferred = viewModelScope.async(
            Dispatchers.IO,
            start = CoroutineStart.LAZY
        ) {
            val bitmap = decodeSemaphore.withPermit {
                if (!isWanted(index)) {
                    throw CancellationException("Frame $index no longer needed")
                }

                if (sourceVideoUri != null && frameUris.isEmpty()) {
                    requireNotNull(videoPreviewDecoder).frameAt(
                        index, _uiState.value.playback.fps
                    )
                } else {
                    decodeSampled(
                        uri = uris[index],
                        maxDimension = maxDecodeDimension,
                        config = Bitmap.Config.ARGB_8888
                    )
                }
            }

            if (frameBytes == 0) frameBytes = bitmap.byteCount
            bitmapCache.put(index, bitmap)
            bitmap
        }

        inFlight[index] = deferred
        deferred.invokeOnCompletion { inFlight.remove(index, deferred) }
        deferred.start()

        return deferred
    }

    private fun isWanted(index: Int): Boolean =
        index >= wantedCenter - BACK_WINDOW &&
            index <= wantedCenter + aheadCount() + 1

    private fun aheadCount(): Int {
        val bytes = frameBytes
        if (bytes <= 0) return DEFAULT_AHEAD

        val capacityFrames =
            (bitmapCache.maxSize().toLong() * 1024L / bytes).toInt()

        return (capacityFrames - 2).coerceIn(1, MAX_AHEAD)
    }

    private fun prefetchAhead(fromIndex: Int) {
        if (sourceVideoUri != null) {
            prefetchVideoAhead(fromIndex)
            return
        }
        val ahead = aheadCount()
        // Image sequences can decode neighbouring frames independently.
        // Video playback deliberately stays sequential on its MediaCodec decoder.
        val sequenceFrameCount = if (sourceVideoUri != null) sourceVideoFrameCount else frameUris.size
        for (offset in 1..ahead) {
            val index = fromIndex + offset
            if (index !in 0 until sequenceFrameCount) break
            warm(index)
        }
    }

    private fun prefetchAround(index: Int) {
        if (sourceVideoUri != null) {
            prefetchVideoAhead(index)
            return
        }
        val radius = minOf(2, aheadCount())
        for (offset in 1..radius) {
            warm(index + offset)
            warm(index - offset)
        }
    }

    /**
     * Decode a small number of upcoming original-video frames ahead of the playhead.
     * A single worker is used because MediaCodec is sequential: launching independent
     * frame requests would contend for the same decoder and force repeated seeks.
     * The worker shares the normal frame cache, so playback can present prefetched
     * frames without changing the decoder or either tracking engine.
     */
    private fun prefetchVideoAhead(fromIndex: Int) {
        if (sourceVideoUri == null || videoPreviewDecoder == null) return
        if (videoPrefetchJob?.isActive == true) return

        val frameCount = sourceVideoFrameCount
        val readAhead = 5
        videoPrefetchJob = viewModelScope.launch(Dispatchers.IO) {
            for (offset in 1..readAhead) {
                currentCoroutineContext().ensureActive()
                val index = fromIndex + offset
                if (index !in 0 until frameCount) break
                if (bitmapCache.get(index) == null) {
                    try {
                        awaitFrame(index)
                    } catch (cancelled: CancellationException) {
                        throw cancelled
                    } catch (_: Throwable) {
                        // Playback will surface a decode error if it reaches this frame.
                        break
                    }
                }
            }
        }
    }

    private fun warm(index: Int) {
        if (sourceVideoUri != null) return
        if (index !in 0 until _uiState.value.playback.frameCount) return
        if (bitmapCache.get(index) == null && inFlight[index] == null) launchDecode(index)
    }

    private fun decodeSampled(
        uri: Uri,
        maxDimension: Int,
        config: Bitmap.Config
    ): Bitmap {
        val resolver = appContext.contentResolver

        val bounds = BitmapFactory.Options().apply {
            inJustDecodeBounds = true
        }

        resolver.openInputStream(uri).use { input ->
            requireNotNull(input) { "Unable to open image." }
            BitmapFactory.decodeStream(input, null, bounds)
        }

        require(bounds.outWidth > 0 && bounds.outHeight > 0) {
            "Invalid image dimensions."
        }

        val options = BitmapFactory.Options().apply {
            inSampleSize = calculateSampleSize(
                bounds.outWidth,
                bounds.outHeight,
                maxDimension
            )
            inPreferredConfig = config
        }

        return resolver.openInputStream(uri).use { input ->
            requireNotNull(input) { "Unable to open image." }
            BitmapFactory.decodeStream(input, null, options)
                ?: error("Unable to decode image.")
        }
    }

    private fun calculateSampleSize(
        width: Int,
        height: Int,
        maxDimension: Int
    ): Int {
        var sampleSize = 1

        while (
            width / sampleSize > maxDimension ||
            height / sampleSize > maxDimension
        ) {
            sampleSize *= 2
        }

        return sampleSize
    }

    private fun thumbnailIndices(frameCount: Int, count: Int): List<Int> {
        if (frameCount <= 0) return emptyList()
        if (count <= 1 || frameCount == 1) return listOf(0)

        val actualCount = minOf(count, frameCount)

        return (0 until actualCount)
            .map { i ->
                (i.toLong() * (frameCount - 1) / (actualCount - 1)).toInt()
            }
            .distinct()
    }

    private fun cacheSizeKb(): Int {
        val budgetMb = (maxHeapMb / 6L).coerceIn(24L, 96L)
        return (budgetMb * 1024L).toInt()
    }

    override fun onCleared() {
        requestJob?.cancel()
        videoPrefetchJob?.cancel()
        thumbnailJob?.cancel()
        motionTrackingJob?.cancel()
        planarTrackingJob?.cancel()
        playbackController.release()
        inFlight.values.forEach { it.cancel() }
        inFlight.clear()
        bitmapCache.evictAll()
        videoPreviewDecoder?.close()
        videoPreviewDecoder = null
        super.onCleared()
    }

    class Factory(
        private val appContext: Context
    ) : ViewModelProvider.Factory {
        @Suppress("UNCHECKED_CAST")
        override fun <T : ViewModel> create(modelClass: Class<T>): T =
            ViewerViewModel(appContext) as T
    }
}
