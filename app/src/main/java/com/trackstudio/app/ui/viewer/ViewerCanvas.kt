package com.trackstudio.app.ui.viewer

import android.graphics.Bitmap
import android.view.MotionEvent
import androidx.media3.exoplayer.ExoPlayer
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.awaitTouchSlopOrCancellation
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.input.pointer.pointerInteropFilter
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.platform.LocalDensity
import com.trackstudio.app.tracking.CameraFeatureObservation
import com.trackstudio.app.tracking.CameraPose
import com.trackstudio.app.tracking.CameraIntrinsics
import com.trackstudio.app.tracking.CameraLandmark
import com.trackstudio.app.tracking.CameraProjectionMath
import com.trackstudio.app.tracking.TrackingAnchorSegment
import com.trackstudio.app.tracking.PlanarPoint
import com.trackstudio.app.motion.model.MotionPoint
import com.trackstudio.app.motion.model.MotionSearchMode
import com.trackstudio.app.motion.model.MotionTrackObservation
import com.trackstudio.app.motion.model.MotionTrackStatus
import androidx.compose.ui.ExperimentalComposeUiApi
import com.trackstudio.app.ui.theme.PanelSurface
import com.trackstudio.app.ui.theme.TextSecondary
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

data class ViewerTransform(
    val zoom: Float = 1f,
    val panX: Float = 0f,
    val panY: Float = 0f
) {
    companion object {
        const val MIN_ZOOM = 1f
        const val MAX_ZOOM = 8f
    }
}

private fun fitPlanarHomography(
    reference: List<Offset>,
    current: List<Offset>
): DoubleArray? {
    if (reference.size != current.size || reference.size < 4) return null
    val weights = DoubleArray(reference.size) { 1.0 }
    var solution: DoubleArray? = null

    repeat(4) {
        val normal = Array(8) { DoubleArray(8) }
        val rhs = DoubleArray(8)
        fun accumulate(row: DoubleArray, target: Double, weight: Double) {
            for (r in 0 until 8) {
                rhs[r] += weight * row[r] * target
                for (c in 0 until 8) normal[r][c] += weight * row[r] * row[c]
            }
        }
        for (i in reference.indices) {
            val u = reference[i].x.toDouble()
            val v = reference[i].y.toDouble()
            val x = current[i].x.toDouble()
            val y = current[i].y.toDouble()
            val w = weights[i]
            accumulate(doubleArrayOf(u, v, 1.0, 0.0, 0.0, 0.0, -u * x, -v * x), x, w)
            accumulate(doubleArrayOf(0.0, 0.0, 0.0, u, v, 1.0, -u * y, -v * y), y, w)
        }
        val augmented = Array(8) { r -> DoubleArray(9) { c ->
            if (c == 8) rhs[r] else normal[r][c]
        } }
        for (column in 0 until 8) {
            var pivot = column
            for (row in column + 1 until 8) {
                if (kotlin.math.abs(augmented[row][column]) > kotlin.math.abs(augmented[pivot][column])) pivot = row
            }
            if (kotlin.math.abs(augmented[pivot][column]) < 1e-10) return null
            val swap = augmented[column]
            augmented[column] = augmented[pivot]
            augmented[pivot] = swap
            val divisor = augmented[column][column]
            for (c in column until 9) augmented[column][c] /= divisor
            for (row in 0 until 8) {
                if (row == column) continue
                val factor = augmented[row][column]
                for (c in column until 9) augmented[row][c] -= factor * augmented[column][c]
            }
        }
        val h = DoubleArray(9) { index -> if (index == 8) 1.0 else augmented[index][8] }
        solution = h
        val residuals = reference.indices.map { i ->
            val u = reference[i].x.toDouble()
            val v = reference[i].y.toDouble()
            val denominator = h[6] * u + h[7] * v + 1.0
            if (kotlin.math.abs(denominator) < 1e-10) Double.POSITIVE_INFINITY else {
                val px = (h[0] * u + h[1] * v + h[2]) / denominator
                val py = (h[3] * u + h[4] * v + h[5]) / denominator
                kotlin.math.hypot(px - current[i].x, py - current[i].y)
            }
        }
        val finite = residuals.filter { it.isFinite() }.sorted()
        if (finite.isEmpty()) return null
        val median = finite[finite.size / 2].coerceAtLeast(0.25)
        val cutoff = median * 1.5
        for (i in weights.indices) {
            val residual = residuals[i]
            weights[i] = if (!residual.isFinite()) 0.0 else if (residual <= cutoff) 1.0 else cutoff / residual
        }
    }
    return solution
}

@OptIn(ExperimentalComposeUiApi::class)
@Composable
fun ViewerCanvas(
    bitmap: Bitmap?,
    trackingPoints: List<CameraFeatureObservation> = emptyList(),
    trackingPointColor: Color = Color(0xFF00E5FF),
    trackingPointSizeDp: Float = 3f,
    trackingPointOutline: Boolean = true,
    trackingPointOpacity: Float = 0.78f,
    anchorSegments: List<TrackingAnchorSegment> = emptyList(),
    showAnchorAxes: Boolean = true,
    showAnchorPin: Boolean = false,
    trackingMarkerStyle: String = "PIN",
    logoRotationX: Float = 0f,
    logoRotationY: Float = 0f,
    logoRotationZ: Float = 0f,
    motionObservations: List<MotionTrackObservation> = emptyList(),
    motionPoints: List<MotionPoint> = emptyList(),
    selectedMotionPointId: String? = null,
    selectedMotionSearchRadiusPx: Float = 36f,
    motionPinAngles: Map<String, Float> = emptyMap(),
    onMotionPointSelected: ((String?) -> Unit)? = null,
    onMotionPointMoved: ((String, Float, Float) -> Unit)? = null,
    trackingCoordinateWidth: Int = 0,
    trackingCoordinateHeight: Int = 0,
    anchorStrokeDp: Float = 2.2f,
    isLoading: Boolean,
    modifier: Modifier = Modifier,
    requestedZoom: Float? = null,
    onZoomChanged: ((Float) -> Unit)? = null,
    onImageCoordinateTap: ((x: Float, y: Float) -> Unit)? = null,
    pointPlacementEnabled: Boolean = false,
    allowPointEditing: Boolean = true,
    planarBoundary: List<PlanarPoint> = emptyList(),
    planarReferenceBoundary: List<PlanarPoint> = emptyList(),
    connectPlanarBoundary: Boolean = true,
    showPlaneGrid: Boolean = false,
    showTestObject: Boolean = false,
    testObjectTranslationX: Float = 0f,
    testObjectTranslationY: Float = 0f,
    testObjectTranslationZ: Float = 0f,
    testObjectScale: Float = 1f,
    testObjectRotationX: Float = 0f,
    testObjectRotationY: Float = 0f,
    testObjectRotationZ: Float = 0f,
    cameraPose: CameraPose? = null,
    cameraIntrinsics: CameraIntrinsics? = null,
    cameraLandmarks: List<CameraLandmark> = emptyList(),
    planeGridTranslationX: Float = 0f,
    planeGridTranslationY: Float = 0f,
    planeGridTranslationZ: Float = 0f,
    planeGridScale: Float = 1f,
    planeGridRotationX: Float = 0f,
    planeGridRotationY: Float = 0f,
    planeGridRotationZ: Float = 0f,
    planarManualPoints: List<PlanarPoint> = emptyList(),
    planarManualSearchRadiusPx: Float = 36f,
    onPlanarCoordinateTap: ((Float, Float) -> Unit)? = null,
    onPlanarPointMoveStarted: (() -> Unit)? = null,
    onPlanarPointMoved: ((Int, Float, Float) -> Unit)? = null,
    onPlanarPointMoveFinished: (() -> Unit)? = null,
    onPlanarPointSelected: ((String, Int) -> Unit)? = null,
    showTrackPointMarkers: Boolean = true,
    cleanupBrushActive: Boolean = false,
    onCleanupStroke: ((List<Offset>) -> Unit)? = null,
    videoPlayer: ExoPlayer? = null,
    renderVideoSurface: Boolean = false,
    backgroundColor: Color = PanelSurface,
    showZoomLabel: Boolean = true
) {
    var containerSize by remember { mutableStateOf(IntSize.Zero) }
    var transform by remember { mutableStateOf(ViewerTransform()) }
    // Pointer input blocks outlive individual recompositions; read the newest
    // viewport transform instead of a stale pan/zoom snapshot.
    val latestTransform by rememberUpdatedState(transform)
    var magnifierImagePosition by remember { mutableStateOf<Offset?>(null) }
    val currentBitmap by rememberUpdatedState(bitmap)
    val currentMotionObservations by rememberUpdatedState(motionObservations)
    val currentMotionPoints by rememberUpdatedState(motionPoints)
    val currentOnMotionPointMoved by rememberUpdatedState(onMotionPointMoved)
    val currentOnMotionPointSelected by rememberUpdatedState(onMotionPointSelected)
    val currentOnImageCoordinateTap by rememberUpdatedState(onImageCoordinateTap)
    val currentPointPlacementEnabled by rememberUpdatedState(pointPlacementEnabled)
    val currentOnPlanarCoordinateTap by rememberUpdatedState(onPlanarCoordinateTap)
    val currentPlanarBoundary by rememberUpdatedState(planarBoundary)
    val currentPlanarManualPoints by rememberUpdatedState(planarManualPoints)
    val currentOnPlanarPointMoveStarted by rememberUpdatedState(onPlanarPointMoveStarted)
    val currentOnPlanarPointMoved by rememberUpdatedState(onPlanarPointMoved)
    val currentOnPlanarPointMoveFinished by rememberUpdatedState(onPlanarPointMoveFinished)
    val currentOnPlanarPointSelected by rememberUpdatedState(onPlanarPointSelected)
    val currentOnCleanupStroke by rememberUpdatedState(onCleanupStroke)
    val currentAllowPointEditing by rememberUpdatedState(allowPointEditing)
    // Single-finger gestures must remain available to point placement and dragging.
    val pointEditingEnabled = allowPointEditing || pointPlacementEnabled || onPlanarPointMoved != null
    val motionHitRadiusPx = with(LocalDensity.current) { 28.dp.toPx() }
    val planarHitRadiusPx = with(LocalDensity.current) { 28.dp.toPx() }
    val trackStudioLogoBitmap = remember { createTrackStudioLogoBitmap() }

    LaunchedEffect(requestedZoom, bitmap) {
        if (bitmap != null && requestedZoom != null) {
            transform = clampTransform(
                transform.copy(zoom = requestedZoom),
                bitmap,
                containerSize
            )
        }
        if (bitmap == null) {
            transform = ViewerTransform()
        }
    }

    Box(
        modifier = modifier
            .background(backgroundColor)
            .onSizeChanged { size ->
                containerSize = size
                transform = clampTransform(transform, bitmap, size)
            }
            .pointerInput(containerSize, cleanupBrushActive, pointEditingEnabled) {
                awaitEachGesture {
                    val firstDown = awaitFirstDown(requireUnconsumed = false)
                    var previousCentroid = firstDown.position
                    var previousSpan = 0f
                    var previousPointerCount = 1
                    while (true) {
                        val event = awaitPointerEvent()
                        val pressed = event.changes.filter { it.pressed }
                        if (pressed.isEmpty()) break
                        val centroid = Offset(
                            pressed.map { it.position.x }.average().toFloat(),
                            pressed.map { it.position.y }.average().toFloat()
                        )
                        val span = if (pressed.size >= 2) {
                            pressed.map { change ->
                                kotlin.math.hypot(
                                    (change.position.x - centroid.x).toDouble(),
                                    (change.position.y - centroid.y).toDouble()
                                ).toFloat()
                            }.average().toFloat()
                        } else 0f
                        // Do not let the viewport pan recognizer consume one-finger
                        // movement while a tracking point can be placed or dragged.
                        // Brush strokes also own one-finger movement; two fingers remain
                        // reserved for viewport pan/zoom in every mode.
                        if (pressed.size == 1 && (cleanupBrushActive || pointEditingEnabled)) {
                            previousCentroid = centroid
                            previousSpan = 0f
                            previousPointerCount = pressed.size
                            continue
                        }
                        if (pressed.size != previousPointerCount) {
                            previousCentroid = centroid
                            previousSpan = span
                            previousPointerCount = pressed.size
                            continue
                        }
                        val pan = centroid - previousCentroid
                        val zoomChange = if (pressed.size >= 2 && previousSpan > 0f && span > 0f) span / previousSpan else 1f
                        val image = currentBitmap
                        if (image != null && (pan != Offset.Zero || zoomChange != 1f)) {
                            val oldZoom = latestTransform.zoom
                            val newZoom = (oldZoom * zoomChange).coerceIn(ViewerTransform.MIN_ZOOM, ViewerTransform.MAX_ZOOM)
                            val zoomRatio = if (oldZoom > 0f) newZoom / oldZoom else 1f
                            val center = Offset(containerSize.width / 2f, containerSize.height / 2f)
                            val newPanX = centroid.x - center.x - (centroid.x - center.x - latestTransform.panX) * zoomRatio + pan.x
                            val newPanY = centroid.y - center.y - (centroid.y - center.y - latestTransform.panY) * zoomRatio + pan.y
                            transform = clampTransform(ViewerTransform(newZoom, newPanX, newPanY), image, containerSize)
                            onZoomChanged?.invoke(newZoom)
                        }
                        previousCentroid = centroid
                        previousSpan = span
                        previousPointerCount = pressed.size
                        if (!cleanupBrushActive || pressed.size >= 2) {
                            event.changes.forEach { change -> if (change.pressed) change.consume() }
                        }
                    }
                }
            }
            .pointerInteropFilter { event ->
                if (bitmap == null || event.actionMasked != MotionEvent.ACTION_SCROLL) {
                    false
                } else {
                    val scrollY = event.getAxisValue(MotionEvent.AXIS_VSCROLL)
                    if (scrollY == 0f) {
                        false
                    } else {
                        val oldZoom = latestTransform.zoom
                        val factor = exp((-scrollY * 0.12f).toDouble()).toFloat()
                        val newZoom = (oldZoom * factor).coerceIn(
                            ViewerTransform.MIN_ZOOM,
                            ViewerTransform.MAX_ZOOM
                        )

                        if (newZoom != oldZoom) {
                            val center = Offset(
                                containerSize.width / 2f,
                                containerSize.height / 2f
                            )
                            val ratio = newZoom / oldZoom

                            transform = clampTransform(
                                ViewerTransform(
                                    zoom = newZoom,
                                    panX = event.x - center.x -
                                        (event.x - center.x - latestTransform.panX) * ratio,
                                    panY = event.y - center.y -
                                        (event.y - center.y - latestTransform.panY) * ratio
                                ),
                                bitmap,
                                containerSize
                            )
                            onZoomChanged?.invoke(newZoom)
                        }
                        true
                    }
                }
            }
            .pointerInput(bitmap, containerSize, trackingCoordinateWidth, trackingCoordinateHeight, allowPointEditing, cleanupBrushActive) {
                if (allowPointEditing && !cleanupBrushActive) awaitEachGesture {
                    val down = awaitFirstDown(requireUnconsumed = false)
                    val image = currentBitmap
                    val pointId = image?.let { image ->
                        findMotionPointAt(
                            down.position, image, containerSize, latestTransform,
                            currentMotionObservations, currentMotionPoints, trackingCoordinateWidth,
                            trackingCoordinateHeight, motionHitRadiusPx
                        )
                    }
                    if (pointId != null) {
                        currentOnMotionPointSelected?.invoke(pointId)
                        down.consume()
                        val drag = awaitTouchSlopOrCancellation(down.id) { change, _ -> change.consume() }
                        if (drag != null && image != null) {
                            fun movePointAt(position: Offset) {
                                val imagePosition = screenToImageCoordinates(position, image, containerSize, latestTransform)
                                magnifierImagePosition = imagePosition
                                imagePosition?.let {
                                    val x = if (trackingCoordinateWidth > 0) it.x * trackingCoordinateWidth / image.width.toFloat() else it.x
                                    val y = if (trackingCoordinateHeight > 0) it.y * trackingCoordinateHeight / image.height.toFloat() else it.y
                                    currentOnMotionPointMoved?.invoke(pointId, x, y)
                                }
                            }
                            try {
                                movePointAt(drag.position)
                                while (true) {
                                    val event = awaitPointerEvent()
                                    val pointer = event.changes.firstOrNull { it.id == down.id } ?: break
                                    if (!pointer.pressed) break
                                    movePointAt(pointer.position)
                                    pointer.consume()
                                }
                            } finally { magnifierImagePosition = null }
                        }
                    } else if ((currentOnImageCoordinateTap != null || currentOnPlanarCoordinateTap != null) && image != null) {
                        // Keep the placement loupe active for the full press. The tap detector
                        // below remains responsible for committing exactly one new point.
                        fun updateLoupe(position: Offset) {
                            magnifierImagePosition = screenToImageCoordinates(position, image, containerSize, latestTransform)
                        }
                        try {
                            updateLoupe(down.position)
                            while (true) {
                                val event = awaitPointerEvent()
                                val pointer = event.changes.firstOrNull { it.id == down.id } ?: break
                                if (!pointer.pressed) break
                                updateLoupe(pointer.position)
                            }
                        } finally { magnifierImagePosition = null }
                    }
                }
            }
            .pointerInput(bitmap, containerSize, trackingCoordinateWidth, trackingCoordinateHeight, currentPlanarManualPoints.size, pointPlacementEnabled, cleanupBrushActive) {
                if (!cleanupBrushActive && !pointPlacementEnabled && (currentOnPlanarPointMoved != null || currentOnPlanarPointSelected != null) && currentPlanarManualPoints.isNotEmpty()) awaitEachGesture {
                    val down = awaitFirstDown(requireUnconsumed = false)
                    val image = currentBitmap ?: return@awaitEachGesture
                    val movePoint = currentOnPlanarPointMoved
                    val imagePosition = screenToImageCoordinates(down.position, image, containerSize, latestTransform)
                        ?: return@awaitEachGesture
                    val scaleX = if (trackingCoordinateWidth > 0) image.width.toFloat() / trackingCoordinateWidth else 1f
                    val scaleY = if (trackingCoordinateHeight > 0) image.height.toFloat() / trackingCoordinateHeight else 1f
                    val nearest = currentPlanarManualPoints.indices.minByOrNull { index ->
                        val dx = currentPlanarManualPoints[index].x.toFloat() * scaleX - imagePosition.x
                        val dy = currentPlanarManualPoints[index].y.toFloat() * scaleY - imagePosition.y
                        dx * dx + dy * dy
                    } ?: return@awaitEachGesture
                    val point = currentPlanarManualPoints[nearest]
                    val dx = point.x.toFloat() * scaleX - imagePosition.x
                    val dy = point.y.toFloat() * scaleY - imagePosition.y
                    val fitScale = min(containerSize.width.toFloat() / image.width, containerSize.height.toFloat() / image.height)
                    val imageHitRadius = planarHitRadiusPx / (fitScale * latestTransform.zoom).coerceAtLeast(0.001f)
                    if (dx * dx + dy * dy > imageHitRadius * imageHitRadius) return@awaitEachGesture
                    currentOnPlanarPointSelected?.invoke("manual", nearest)
                    down.consume()
                    val drag = awaitTouchSlopOrCancellation(down.id) { change, _ -> change.consume() }
                    if (drag != null && movePoint != null) {
                        currentOnPlanarPointMoveStarted?.invoke()
                        fun updatePoint(position: Offset) {
                            val moved = screenToImageCoordinates(position, image, containerSize, latestTransform) ?: return
                            magnifierImagePosition = moved
                            val x = if (trackingCoordinateWidth > 0) moved.x * trackingCoordinateWidth / image.width.toFloat() else moved.x
                            val y = if (trackingCoordinateHeight > 0) moved.y * trackingCoordinateHeight / image.height.toFloat() else moved.y
                            movePoint(nearest, x, y)
                        }
                        try {
                            updatePoint(drag.position)
                            while (true) {
                                val event = awaitPointerEvent()
                                val pointer = event.changes.firstOrNull { it.id == down.id } ?: break
                                if (!pointer.pressed) break
                                updatePoint(pointer.position)
                                pointer.consume()
                            }
                        } finally {
                            magnifierImagePosition = null
                            currentOnPlanarPointMoveFinished?.invoke()
                        }
                    }
                }
            }
            .pointerInput(bitmap, containerSize, trackingCoordinateWidth, trackingCoordinateHeight, currentPlanarBoundary.size, pointPlacementEnabled, cleanupBrushActive) {
                // Manual-point mode renders the same coordinates in both collections.
                // Handle those points once, not with two competing pointer-input detectors.
                if (!cleanupBrushActive && !pointPlacementEnabled && (currentOnPlanarPointMoved != null || currentOnPlanarPointSelected != null) &&
                    currentPlanarBoundary.isNotEmpty() &&
                    currentPlanarBoundary != currentPlanarManualPoints
                ) awaitEachGesture {
                    val down = awaitFirstDown(requireUnconsumed = false)
                    val image = currentBitmap ?: return@awaitEachGesture
                    val movePoint = currentOnPlanarPointMoved
                    val boundary = currentPlanarBoundary
                    if (boundary.isEmpty()) return@awaitEachGesture
                    val imagePosition = screenToImageCoordinates(down.position, image, containerSize, latestTransform)
                        ?: return@awaitEachGesture
                    val scaleX = if (trackingCoordinateWidth > 0) image.width.toFloat() / trackingCoordinateWidth else 1f
                    val scaleY = if (trackingCoordinateHeight > 0) image.height.toFloat() / trackingCoordinateHeight else 1f
                    val nearest = boundary.indices.minByOrNull { index ->
                        val dx = boundary[index].x.toFloat() * scaleX - imagePosition.x
                        val dy = boundary[index].y.toFloat() * scaleY - imagePosition.y
                        dx * dx + dy * dy
                    } ?: return@awaitEachGesture
                    val vertex = boundary[nearest]
                    val dx = vertex.x.toFloat() * scaleX - imagePosition.x
                    val dy = vertex.y.toFloat() * scaleY - imagePosition.y
                    val fitScale = min(
                        containerSize.width.toFloat() / image.width,
                        containerSize.height.toFloat() / image.height
                    )
                    val imageHitRadius = planarHitRadiusPx / (fitScale * latestTransform.zoom).coerceAtLeast(0.001f)
                    if (dx * dx + dy * dy > imageHitRadius * imageHitRadius) return@awaitEachGesture
                    currentOnPlanarPointSelected?.invoke("boundary", nearest)
                    down.consume()
                    val drag = awaitTouchSlopOrCancellation(down.id) { change, _ -> change.consume() }
                    if (drag != null && movePoint != null) {
                        currentOnPlanarPointMoveStarted?.invoke()
                        fun updateVertex(position: Offset) {
                            screenToImageCoordinates(position, image, containerSize, latestTransform)?.let { point ->
                                magnifierImagePosition = point
                                val x = if (trackingCoordinateWidth > 0) point.x * trackingCoordinateWidth / image.width.toFloat() else point.x
                                val y = if (trackingCoordinateHeight > 0) point.y * trackingCoordinateHeight / image.height.toFloat() else point.y
                                movePoint(nearest, x, y)
                            }
                        }
                        try {
                            updateVertex(drag.position)
                            while (true) {
                                val event = awaitPointerEvent()
                                val pointer = event.changes.firstOrNull { it.id == down.id } ?: break
                                if (!pointer.pressed) break
                                updateVertex(pointer.position)
                                pointer.consume()
                            }
                        } finally {
                            magnifierImagePosition = null
                            currentOnPlanarPointMoveFinished?.invoke()
                        }
                    }
                }
            }
            .pointerInput(bitmap, containerSize, trackingCoordinateWidth, trackingCoordinateHeight, cleanupBrushActive) {
                if (!cleanupBrushActive) detectTapGestures(
                    onDoubleTap = { position ->
                        val image = currentBitmap ?: return@detectTapGestures

                        val nextZoom = when {
                            latestTransform.zoom < 1.5f -> 2f
                            latestTransform.zoom < 3f -> 4f
                            else -> 1f
                        }

                        if (nextZoom == 1f) {
                            transform = ViewerTransform()
                        } else {
                            val center = Offset(
                                containerSize.width / 2f,
                                containerSize.height / 2f
                            )
                            val ratio = nextZoom / latestTransform.zoom

                            transform = clampTransform(
                                ViewerTransform(
                                    zoom = nextZoom,
                                    panX = position.x - center.x -
                                        (position.x - center.x - latestTransform.panX) * ratio,
                                    panY = position.y - center.y -
                                        (position.y - center.y - latestTransform.panY) * ratio
                                ),
                                image,
                                containerSize
                            )
                        }

                        onZoomChanged?.invoke(nextZoom)
                    },
                    onTap = { position ->
                        val image = currentBitmap
                        if (currentOnPlanarCoordinateTap != null && image != null) {
                            val imagePosition = screenToImageCoordinates(position, image, containerSize, latestTransform)
                                ?: return@detectTapGestures
                            if (currentPointPlacementEnabled) {
                                // Add mode is deliberately not a hit-test mode: every tap
                                // places one point, even when it lands near an existing one.
                                currentOnPlanarCoordinateTap?.invoke(imagePosition.x, imagePosition.y)
                            } else {
                                val scaleX = if (trackingCoordinateWidth > 0) image.width.toFloat() / trackingCoordinateWidth else 1f
                                val scaleY = if (trackingCoordinateHeight > 0) image.height.toFloat() / trackingCoordinateHeight else 1f
                                val fitScale = min(containerSize.width.toFloat() / image.width, containerSize.height.toFloat() / image.height) *
                                    latestTransform.zoom
                                val candidates = buildList {
                                    currentPlanarManualPoints.forEachIndexed { index, point -> add(Triple("manual", index, point)) }
                                    if (currentPlanarBoundary != currentPlanarManualPoints) {
                                        currentPlanarBoundary.forEachIndexed { index, point -> add(Triple("boundary", index, point)) }
                                    }
                                }
                                val nearest = candidates.minByOrNull { (_, _, point) ->
                                    val dx = (point.x.toFloat() * scaleX - imagePosition.x) * fitScale
                                    val dy = (point.y.toFloat() * scaleY - imagePosition.y) * fitScale
                                    dx * dx + dy * dy
                                }
                                val hit = nearest?.let { (kind, index, point) ->
                                    val dx = (point.x.toFloat() * scaleX - imagePosition.x) * fitScale
                                    val dy = (point.y.toFloat() * scaleY - imagePosition.y) * fitScale
                                    if (dx * dx + dy * dy <= planarHitRadiusPx * planarHitRadiusPx) kind to index else null
                                }
                                if (hit != null) currentOnPlanarPointSelected?.invoke(hit.first, hit.second)
                            }
                        } else if (currentAllowPointEditing && image != null) {
                            val pointId = findMotionPointAt(
                                position, image, containerSize, latestTransform,
                                currentMotionObservations, currentMotionPoints, trackingCoordinateWidth,
                                trackingCoordinateHeight, motionHitRadiusPx
                            )
                            if (pointId != null) {
                                currentOnMotionPointSelected?.invoke(pointId)
                            } else {
                                currentOnMotionPointSelected?.invoke(null)
                                if (currentPointPlacementEnabled && currentOnImageCoordinateTap != null) {
                                    screenToImageCoordinates(position, image, containerSize, latestTransform)?.let { imagePosition ->
                                        currentOnImageCoordinateTap?.invoke(imagePosition.x, imagePosition.y)
                                    }
                                }
                            }
                        }
                    }
                )
            }
            .pointerInput(bitmap, containerSize, cleanupBrushActive) {
                if (cleanupBrushActive) awaitEachGesture {
                    val down = awaitFirstDown(requireUnconsumed = false)
                    val image = currentBitmap ?: return@awaitEachGesture
                    val stroke = mutableListOf<Offset>()
                    screenToImageCoordinates(down.position, image, containerSize, latestTransform)?.let(stroke::add)
                    down.consume()
                    while (true) {
                        val event = awaitPointerEvent()
                        if (event.changes.count { it.pressed } >= 2) break
                        val pointer = event.changes.firstOrNull { it.id == down.id } ?: break
                        if (!pointer.pressed) break
                        screenToImageCoordinates(pointer.position, image, containerSize, latestTransform)?.let { point ->
                            val last = stroke.lastOrNull()
                            if (last == null || kotlin.math.hypot((point.x - last.x).toDouble(), (point.y - last.y).toDouble()) >= 1.5) stroke.add(point)
                        }
                        pointer.consume()
                    }
                    if (stroke.isNotEmpty()) currentOnCleanupStroke?.invoke(stroke)
                }
            },
        contentAlignment = Alignment.Center
    ) {
        if (renderVideoSurface && videoPlayer != null) {
            VideoPlaybackSurface(
                player = videoPlayer,
                modifier = Modifier.fillMaxSize().graphicsLayer {
                    scaleX = transform.zoom
                    scaleY = transform.zoom
                    translationX = transform.panX
                    translationY = transform.panY
                }
            )
        }
        if (bitmap != null) {
            if (!renderVideoSurface) Image(
                bitmap = bitmap.asImageBitmap(),
                contentDescription = "Current frame",
                contentScale = ContentScale.Fit,
                modifier = Modifier
                    .fillMaxSize()
                    .graphicsLayer {
                        scaleX = transform.zoom
                        scaleY = transform.zoom
                        translationX = transform.panX
                        translationY = transform.panY
                    }
            )

            magnifierImagePosition?.let { imagePosition ->
                Canvas(Modifier.align(Alignment.TopStart).padding(10.dp).size(132.dp)) {
                    val sourceSide = minOf(56, bitmap.width, bitmap.height)
                    val sourceLeft = (imagePosition.x.roundToInt() - sourceSide / 2).coerceIn(0, bitmap.width - sourceSide)
                    val sourceTop = (imagePosition.y.roundToInt() - sourceSide / 2).coerceIn(0, bitmap.height - sourceSide)
                    drawRect(Color(0xF0101820))
                    drawImage(
                        image = bitmap.asImageBitmap(),
                        srcOffset = IntOffset(sourceLeft, sourceTop),
                        srcSize = IntSize(sourceSide, sourceSide),
                        dstOffset = IntOffset.Zero,
                        dstSize = IntSize(size.width.toInt(), size.height.toInt()),
                        filterQuality = FilterQuality.None
                    )
                    val center = Offset(size.width / 2f, size.height / 2f)
                    drawLine(Color(0xFFFFD166), Offset(center.x - 18.dp.toPx(), center.y), Offset(center.x + 18.dp.toPx(), center.y), 1.dp.toPx())
                    drawLine(Color(0xFFFFD166), Offset(center.x, center.y - 18.dp.toPx()), Offset(center.x, center.y + 18.dp.toPx()), 1.dp.toPx())
                    drawCircle(Color(0xFFFFD166), 3.dp.toPx(), center, style = Stroke(1.dp.toPx()))
                    drawRect(Color.White.copy(alpha = 0.85f), style = Stroke(1.dp.toPx()))
                }
            }

            if (trackingPoints.isNotEmpty() || anchorSegments.isNotEmpty() || motionObservations.isNotEmpty() || planarBoundary.isNotEmpty() || planarManualPoints.isNotEmpty() || (showAnchorPin && trackingMarkerStyle == "LOGO")) {
                // Compact 3DEqualizer-inspired track reticle: fine arms, a
                // clear center gap and a tiny center target. Keep dimensions in
                // screen-independent dp so markers stay unobtrusive on phones.
                val markerHalfSize = with(LocalDensity.current) { trackingPointSizeDp.coerceIn(2f, 5.5f).dp.toPx() }
                val markerStroke = with(LocalDensity.current) { 0.7.dp.toPx() }
                val markerOutline = markerStroke + with(LocalDensity.current) { 0.65.dp.toPx() }
                val anchorStroke = with(LocalDensity.current) { anchorStrokeDp.coerceIn(1f, 5f).dp.toPx() }
                val pinScale = trackingPointSizeDp.coerceIn(2f, 5.5f) / 3f
                val anchorPinWidth = with(LocalDensity.current) { (9f * pinScale).dp.toPx() }
                val anchorPinHeight = with(LocalDensity.current) { (15f * pinScale).dp.toPx() }
                val anchorPinOutline = with(LocalDensity.current) { 0.7.dp.toPx() }
                val markerOpacity = trackingPointOpacity.coerceIn(0f, 1f)
                val visibleMarkerColor = trackingPointColor.copy(alpha = trackingPointColor.alpha * markerOpacity)
                Canvas(
                    modifier = Modifier.fillMaxSize().graphicsLayer {
                        scaleX = transform.zoom
                        scaleY = transform.zoom
                        translationX = transform.panX
                        translationY = transform.panY
                    }
                ) {
                    val fitScale = min(size.width / bitmap.width, size.height / bitmap.height)
                    val imageLeft = (size.width - bitmap.width * fitScale) * 0.5f
                    val imageTop = (size.height - bitmap.height * fitScale) * 0.5f
                    val coordinateScaleX = if (trackingCoordinateWidth > 0) bitmap.width.toFloat() / trackingCoordinateWidth else 1f
                    val coordinateScaleY = if (trackingCoordinateHeight > 0) bitmap.height.toFloat() / trackingCoordinateHeight else 1f
                    fun projectSurfacePoint(point: PlanarPoint): Offset = Offset(
                        imageLeft + point.x.toFloat() * coordinateScaleX * fitScale,
                        imageTop + point.y.toFloat() * coordinateScaleY * fitScale
                    )
                    // Planar handles deliberately use the same open four-arm
                    // reticle geometry as Motion Tracker points. Keep the surface
                    // outline separate so the editing affordance stays consistent.
                    fun drawPlanarPointReticle(center: Offset, color: Color) {
                        val arm = (trackingPointSizeDp.coerceIn(2f, 5.5f) * 2.2f).dp.toPx()
                        val centerGap = 2.dp.toPx()
                        val thinStroke = 0.75.dp.toPx()
                        val arms = listOf(
                            Offset(center.x - arm, center.y) to Offset(center.x - centerGap, center.y),
                            Offset(center.x + centerGap, center.y) to Offset(center.x + arm, center.y),
                            Offset(center.x, center.y - arm) to Offset(center.x, center.y - centerGap),
                            Offset(center.x, center.y + centerGap) to Offset(center.x, center.y + arm)
                        )
                        arms.forEach { (start, end) ->
                            if (trackingPointOutline) {
                                drawLine(Color.Black.copy(alpha = 0.9f * markerOpacity), start, end,
                                    strokeWidth = thinStroke + 0.8.dp.toPx())
                            }
                            drawLine(color, start, end, strokeWidth = thinStroke)
                        }
                        drawCircle(color, 1.15.dp.toPx(), center)
                    }
                    if ((showPlaneGrid || showTestObject) && planarBoundary.size >= 4) {
                        val reference = planarReferenceBoundary.takeIf {
                            it.size == planarBoundary.size && it.size >= 4
                        } ?: planarBoundary
                        val referencePoints = reference.map(::projectSurfacePoint)
                        val currentPoints = planarBoundary.map(::projectSurfacePoint)
                        val minX = referencePoints.minOf { it.x }
                        val maxX = referencePoints.maxOf { it.x }
                        val minY = referencePoints.minOf { it.y }
                        val maxY = referencePoints.maxOf { it.y }
                        val spanX = (maxX - minX).coerceAtLeast(1f)
                        val spanY = (maxY - minY).coerceAtLeast(1f)
                        val normalizedReference = referencePoints.map {
                            Offset((it.x - minX) / spanX, (it.y - minY) / spanY)
                        }
                        // Fit one projective transform from every reference/current pair.
                        // Iteratively reweighted least squares keeps all distributed points
                        // involved while reducing the influence of mismatched features.
                        val homography = fitPlanarHomography(normalizedReference, currentPoints)
                        if (homography != null) {
                            fun project(u: Float, v: Float): Offset? {
                                val denominator = homography[6] * u + homography[7] * v + homography[8]
                                if (!denominator.isFinite() || kotlin.math.abs(denominator) < 1e-9) return null
                                val x = (homography[0] * u + homography[1] * v + homography[2]) / denominator
                                val y = (homography[3] * u + homography[4] * v + homography[5]) / denominator
                                return if (x.isFinite() && y.isFinite()) Offset(x.toFloat(), y.toFloat()) else null
                            }
                            fun transformLogoPoint(u: Float, v: Float): Offset? {
                                val lx = (u - 0.5f) * planeGridScale.coerceIn(0.1f, 5f)
                                val ly = (v - 0.5f) * planeGridScale.coerceIn(0.1f, 5f)
                                val rx = Math.toRadians(planeGridRotationX.toDouble())
                                val ry = Math.toRadians(planeGridRotationY.toDouble())
                                val rz = Math.toRadians(planeGridRotationZ.toDouble())
                                val y1 = ly * kotlin.math.cos(rx).toFloat()
                                val z1 = ly * kotlin.math.sin(rx).toFloat()
                                val x2 = lx * kotlin.math.cos(ry).toFloat() + z1 * kotlin.math.sin(ry).toFloat()
                                val z2 = -lx * kotlin.math.sin(ry).toFloat() + z1 * kotlin.math.cos(ry).toFloat()
                                val x3 = x2 * kotlin.math.cos(rz).toFloat() - y1 * kotlin.math.sin(rz).toFloat()
                                val y3 = x2 * kotlin.math.sin(rz).toFloat() + y1 * kotlin.math.cos(rz).toFloat()
                                val perspective = (1f / (1f + z2 * 0.8f + planeGridTranslationZ * 0.15f)
                                    .coerceAtLeast(0.2f)).coerceIn(0.25f, 4f)
                                val mappedU = 0.5f + (x3 + planeGridTranslationX * 0.5f) * perspective
                                val mappedV = 0.5f + (y3 + planeGridTranslationY * 0.5f) * perspective
                                return project(mappedU, mappedV)
                            }
                            if (showPlaneGrid) {
                            val left = 0.17f
                            val right = 0.83f
                            val top = 0.37f
                            val bottom = 0.63f
                            val corners = listOf(
                                transformLogoPoint(left, top),
                                transformLogoPoint(right, top),
                                transformLogoPoint(right, bottom),
                                transformLogoPoint(left, bottom)
                            )
                            if (corners.all { it != null }) {
                                val destination = floatArrayOf(
                                    corners[0]!!.x, corners[0]!!.y,
                                    corners[1]!!.x, corners[1]!!.y,
                                    corners[2]!!.x, corners[2]!!.y,
                                    corners[3]!!.x, corners[3]!!.y
                                )
                                val source = floatArrayOf(
                                    0f, 0f,
                                    trackStudioLogoBitmap.width.toFloat(), 0f,
                                    trackStudioLogoBitmap.width.toFloat(), trackStudioLogoBitmap.height.toFloat(),
                                    0f, trackStudioLogoBitmap.height.toFloat()
                                )
                                val matrix = android.graphics.Matrix()
                                if (matrix.setPolyToPoly(source, 0, destination, 0, 4)) {
                                    val nativeCanvas = drawContext.canvas.nativeCanvas
                                    val checkpoint = nativeCanvas.save()
                                    nativeCanvas.concat(matrix)
                                    nativeCanvas.drawBitmap(
                                        trackStudioLogoBitmap, 0f, 0f,
                                        android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG or android.graphics.Paint.FILTER_BITMAP_FLAG).apply {
                                            alpha = (markerOpacity.coerceIn(0f, 1f) * 255f).roundToInt()
                                        }
                                    )
                                    nativeCanvas.restoreToCount(checkpoint)
                                }
                            }
                            }
                            if (showTestObject) {
                                fun objectPoint(u: Float, v: Float, depth: Float): Offset? {
                                    val sx = (u - 0.5f) * testObjectScale.coerceIn(0.1f, 5f)
                                    val sy = (v - 0.5f) * testObjectScale.coerceIn(0.1f, 5f)
                                    val rx = Math.toRadians(testObjectRotationX.toDouble())
                                    val ry = Math.toRadians(testObjectRotationY.toDouble())
                                    val rz = Math.toRadians(testObjectRotationZ.toDouble())
                                    val y1 = sy * kotlin.math.cos(rx).toFloat() - depth * kotlin.math.sin(rx).toFloat()
                                    val z1 = sy * kotlin.math.sin(rx).toFloat() + depth * kotlin.math.cos(rx).toFloat()
                                    val x2 = sx * kotlin.math.cos(ry).toFloat() + z1 * kotlin.math.sin(ry).toFloat()
                                    val z2 = -sx * kotlin.math.sin(ry).toFloat() + z1 * kotlin.math.cos(ry).toFloat()
                                    val x3 = x2 * kotlin.math.cos(rz).toFloat() - y1 * kotlin.math.sin(rz).toFloat()
                                    val y3 = x2 * kotlin.math.sin(rz).toFloat() + y1 * kotlin.math.cos(rz).toFloat()
                                    val perspective = (1f / (1f + z2 * 0.8f + testObjectTranslationZ * 0.15f).coerceAtLeast(0.2f)).coerceIn(0.25f, 4f)
                                    return project(0.5f + (x3 + testObjectTranslationX * 0.5f) * perspective,
                                        0.5f + (y3 + testObjectTranslationY * 0.5f) * perspective)
                                }
                                val a = 0.34f
                                val b = 0.66f
                                val d = 0.20f
                                val cube = listOf(
                                    objectPoint(a, a, 0f), objectPoint(b, a, 0f), objectPoint(b, b, 0f), objectPoint(a, b, 0f),
                                    objectPoint(a + d, a - d, 0.25f), objectPoint(b + d, a - d, 0.25f),
                                    objectPoint(b + d, b - d, 0.25f), objectPoint(a + d, b - d, 0.25f)
                                )
                                if (cube.all { it != null }) {
                                    val p = cube.map { it!! }
                                    val faces = listOf(listOf(0, 1, 2, 3), listOf(0, 1, 5, 4), listOf(1, 2, 6, 5))
                                    val fills = listOf(Color(0x4436D9C5), Color(0x3358A6FF), Color(0x33FFFFFF))
                                    faces.forEachIndexed { index, face ->
                                        val path = Path().apply {
                                            moveTo(p[face[0]].x, p[face[0]].y)
                                            face.drop(1).forEach { pointIndex -> lineTo(p[pointIndex].x, p[pointIndex].y) }
                                            close()
                                        }
                                        drawPath(path, fills[index])
                                    }
                                    listOf(0 to 1, 1 to 2, 2 to 3, 3 to 0, 4 to 5, 5 to 6, 6 to 7, 7 to 4, 0 to 4, 1 to 5, 2 to 6, 3 to 7)
                                        .forEach { (from, to) -> drawLine(Color(0xFF36D9C5), p[from], p[to], strokeWidth = 2.dp.toPx()) }
                                }
                            }
                        }
                    }
                    // In 3D Cam Track, the same Test Object cube is a world-space object.
                    // Its vertices are projected through this frame's solved world-to-camera pose,
                    // so it stays fixed in the reconstructed scene as the footage moves.
                    if (showTestObject && cameraPose != null &&
                        cameraPose.status != com.trackstudio.app.tracking.CameraPoseStatus.UNREGISTERED &&
                        cameraIntrinsics != null && cameraLandmarks.size >= 8 &&
                        trackingCoordinateWidth > 0 && trackingCoordinateHeight > 0
                    ) {
                        val scenePoints = cameraLandmarks.asSequence()
                            .filter {
                                it.observationCount >= 2 &&
                                    it.position.x.isFinite() && it.position.y.isFinite() && it.position.z.isFinite()
                            }
                            .take(1800)
                            .map { it.position }
                            .toList()
                        if (scenePoints.size >= 8) {
                            val centerX = scenePoints.map { it.x }.average()
                            val centerY = scenePoints.map { it.y }.average()
                            val centerZ = scenePoints.map { it.z }.average()
                            val minX = scenePoints.minOf { it.x }
                            val maxX = scenePoints.maxOf { it.x }
                            val minY = scenePoints.minOf { it.y }
                            val maxY = scenePoints.maxOf { it.y }
                            val minZ = scenePoints.minOf { it.z }
                            val maxZ = scenePoints.maxOf { it.z }
                            val sceneScale = sqrt(
                                (maxX - minX) * (maxX - minX) +
                                    (maxY - minY) * (maxY - minY) +
                                    (maxZ - minZ) * (maxZ - minZ)
                            ).coerceAtLeast(0.25)
                            val half = sceneScale * 0.045 * testObjectScale.coerceIn(0.1f, 5f)
                            val objectCenterX = centerX + testObjectTranslationX * sceneScale * 0.25
                            val objectCenterY = centerY + testObjectTranslationY * sceneScale * 0.25
                            val objectCenterZ = centerZ + testObjectTranslationZ * sceneScale * 0.25
                            val rx = Math.toRadians(testObjectRotationX.toDouble())
                            val ry = Math.toRadians(testObjectRotationY.toDouble())
                            val rz = Math.toRadians(testObjectRotationZ.toDouble())
                            fun projectCubeCorner(sx: Double, sy: Double, sz: Double): Offset? {
                                val y1 = sy * kotlin.math.cos(rx) - sz * kotlin.math.sin(rx)
                                val z1 = sy * kotlin.math.sin(rx) + sz * kotlin.math.cos(rx)
                                val x2 = sx * kotlin.math.cos(ry) + z1 * kotlin.math.sin(ry)
                                val z2 = -sx * kotlin.math.sin(ry) + z1 * kotlin.math.cos(ry)
                                val x3 = x2 * kotlin.math.cos(rz) - y1 * kotlin.math.sin(rz)
                                val y3 = x2 * kotlin.math.sin(rz) + y1 * kotlin.math.cos(rz)
                                val projected = CameraProjectionMath.projectWorldPoint(
                                    objectCenterX + x3, objectCenterY + y3, objectCenterZ + z2,
                                    cameraPose, cameraIntrinsics
                                ) ?: return null
                                val px = projected[0].toFloat()
                                val py = projected[1].toFloat()
                                if (px !in -bitmap.width.toFloat()..(bitmap.width * 2f) ||
                                    py !in -bitmap.height.toFloat()..(bitmap.height * 2f)
                                ) return null
                                return Offset(
                                    imageLeft + px * coordinateScaleX * fitScale,
                                    imageTop + py * coordinateScaleY * fitScale
                                )
                            }
                            val cube = listOf(
                                projectCubeCorner(-half, -half, -half),
                                projectCubeCorner(half, -half, -half),
                                projectCubeCorner(half, half, -half),
                                projectCubeCorner(-half, half, -half),
                                projectCubeCorner(-half, -half, half),
                                projectCubeCorner(half, -half, half),
                                projectCubeCorner(half, half, half),
                                projectCubeCorner(-half, half, half)
                            )
                            if (cube.all { it != null }) {
                                val points = cube.map { it!! }
                                val faces = listOf(
                                    listOf(0, 1, 2, 3),
                                    listOf(0, 1, 5, 4),
                                    listOf(1, 2, 6, 5)
                                )
                                val fills = listOf(Color(0x4436D9C5), Color(0x3358A6FF), Color(0x33FFFFFF))
                                faces.forEachIndexed { index, face ->
                                    val path = Path().apply {
                                        moveTo(points[face[0]].x, points[face[0]].y)
                                        face.drop(1).forEach { pointIndex ->
                                            lineTo(points[pointIndex].x, points[pointIndex].y)
                                        }
                                        close()
                                    }
                                    drawPath(path, fills[index])
                                }
                                listOf(
                                    0 to 1, 1 to 2, 2 to 3, 3 to 0,
                                    4 to 5, 5 to 6, 6 to 7, 7 to 4,
                                    0 to 4, 1 to 5, 2 to 6, 3 to 7
                                ).forEach { (from, to) ->
                                    drawLine(Color(0xFF36D9C5), points[from], points[to], strokeWidth = 2.dp.toPx())
                                }
                            }
                        }
                    }
                    if (showTrackPointMarkers && planarBoundary.isNotEmpty() &&
                        planarBoundary != planarManualPoints
                    ) {
                        val path = Path()
                        planarBoundary.forEachIndexed { index, point ->
                            val planarCenter = projectSurfacePoint(point)
                            if (connectPlanarBoundary) {
                                if (index == 0) path.moveTo(planarCenter.x, planarCenter.y)
                                else path.lineTo(planarCenter.x, planarCenter.y)
                            }
                            drawPlanarPointReticle(planarCenter, visibleMarkerColor)
                        }
                        if (connectPlanarBoundary && planarBoundary.size >= 3) path.close()
                        if (connectPlanarBoundary) {
                            drawPath(path, visibleMarkerColor.copy(alpha = visibleMarkerColor.alpha * markerOpacity),
                                style = Stroke(width = 0.8.dp.toPx()))
                        }
                    }
                    if (showTrackPointMarkers) planarManualPoints.forEach { point ->
                        val center = projectSurfacePoint(point)
                        val searchRadius = planarManualSearchRadiusPx.coerceIn(12f, 240f) *
                            coordinateScaleX * fitScale
                        drawCircleSearchReticle(center, searchRadius, visibleMarkerColor)
                    }
                    if (showAnchorAxes) anchorSegments.forEach { segment ->
                        val startPoint = Offset(
                            imageLeft + segment.startX * coordinateScaleX * fitScale,
                            imageTop + segment.startY * coordinateScaleY * fitScale
                        )
                        val endPoint = Offset(
                            imageLeft + segment.endX * coordinateScaleX * fitScale,
                            imageTop + segment.endY * coordinateScaleY * fitScale
                        )
                        drawLine(
                            color = Color(segment.colorArgb).let { it.copy(alpha = it.alpha * markerOpacity) },
                            start = startPoint,
                            end = endPoint,
                            strokeWidth = anchorStroke,
                            cap = androidx.compose.ui.graphics.StrokeCap.Round
                        )
                    }
                    if (showTrackPointMarkers) motionObservations.forEach { observation ->
                        val center = Offset(
                            imageLeft + observation.x * coordinateScaleX * fitScale,
                            imageTop + observation.y * coordinateScaleY * fitScale
                        )
                        val selected = observation.pointId == selectedMotionPointId
                        val baseMotionColor = when (observation.status) {
                            MotionTrackStatus.TRACKED -> if (selected) Color(0xFF36E0B5) else trackingPointColor
                            MotionTrackStatus.LOST -> Color(0xFFFF5B68)
                        }
                        val pointColor = baseMotionColor.copy(alpha = baseMotionColor.alpha * markerOpacity)
                        val pointModel = motionPoints.firstOrNull { it.id == observation.pointId }
                        val radiusPx = (pointModel?.searchRadiusPx ?: if (selected) selectedMotionSearchRadiusPx else 36f)
                            .coerceIn(12f, 240f)
                        val searchRadius = radiusPx * coordinateScaleX * fitScale
                        val mode = pointModel?.searchMode ?: MotionSearchMode.POINT
                        val regionColor = pointColor.copy(alpha = pointColor.alpha * 0.62f)
                        if (mode == MotionSearchMode.CIRCLE) {
                            // Match the Planar Circle Search reticle styling only.
                            // Motion feature detection and tracking remain unchanged.
                            drawCircleSearchReticle(center, searchRadius, pointColor)
                        } else {
                            drawRect(
                                color = regionColor,
                                topLeft = Offset(center.x - searchRadius, center.y - searchRadius),
                                size = Size(searchRadius * 2f, searchRadius * 2f),
                                style = Stroke(
                                    width = if (selected) 1.2f else 0.8f,
                                    pathEffect = PathEffect.dashPathEffect(floatArrayOf(5f, 5f), 0f)
                                )
                            )
                            val arm = (trackingPointSizeDp.coerceIn(2f, 5.5f) * 2.2f).dp.toPx()
                            val centerGap = 2.dp.toPx()
                            val thinStroke = if (selected) 0.75.dp.toPx() else 0.65.dp.toPx()
                            val arms = listOf(
                                Offset(center.x - arm, center.y) to Offset(center.x - centerGap, center.y),
                                Offset(center.x + centerGap, center.y) to Offset(center.x + arm, center.y),
                                Offset(center.x, center.y - arm) to Offset(center.x, center.y - centerGap),
                                Offset(center.x, center.y + centerGap) to Offset(center.x, center.y + arm)
                            )
                            arms.forEach { (start, end) ->
                                if (trackingPointOutline) drawLine(Color.Black.copy(alpha = 0.9f * markerOpacity), start, end, strokeWidth = thinStroke + 0.8.dp.toPx())
                                drawLine(pointColor, start, end, strokeWidth = thinStroke)
                            }
                        }
                    }
                    trackingPoints.forEach { point ->
                        val x = imageLeft + point.x.toFloat() * coordinateScaleX * fitScale
                        val y = imageTop + point.y.toFloat() * coordinateScaleY * fitScale
                        if (x >= imageLeft && x <= imageLeft + bitmap.width * fitScale &&
                            y >= imageTop && y <= imageTop + bitmap.height * fitScale
                        ) {
                            val center = Offset(x, y)
                            val gap = 1.8.dp.toPx()
                            val arms = listOf(
                                Offset(center.x - markerHalfSize, center.y) to Offset(center.x - gap, center.y),
                                Offset(center.x + gap, center.y) to Offset(center.x + markerHalfSize, center.y),
                                Offset(center.x, center.y - markerHalfSize) to Offset(center.x, center.y - gap),
                                Offset(center.x, center.y + gap) to Offset(center.x, center.y + markerHalfSize)
                            )
                            arms.forEach { (start, end) ->
                                if (trackingPointOutline) drawLine(
                                    color = Color.Black.copy(alpha = 0.92f * markerOpacity),
                                    start = start, end = end, strokeWidth = markerOutline,
                                    cap = androidx.compose.ui.graphics.StrokeCap.Square
                                )
                                drawLine(color = visibleMarkerColor, start = start, end = end,
                                    strokeWidth = markerStroke, cap = androidx.compose.ui.graphics.StrokeCap.Square)
                            }
                        }
                    }
                    if (showAnchorPin) {
                        fun pinPoint(tip: Offset, x: Float, y: Float, angleDegrees: Float): Offset {
                            val radians = Math.toRadians(angleDegrees.toDouble())
                            val cosine = kotlin.math.cos(radians).toFloat()
                            val sine = kotlin.math.sin(radians).toFloat()
                            return Offset(
                                tip.x + x * cosine - y * sine,
                                tip.y + x * sine + y * cosine
                            )
                        }
                        fun drawTrackingPin(tip: Offset, angleDegrees: Float, color: Color) {
                            val w = anchorPinWidth
                            val h = anchorPinHeight
                            val path = Path().apply {
                                moveTo(tip.x, tip.y)
                                val p1 = pinPoint(tip, -w * 0.12f, -h * 0.28f, angleDegrees)
                                val p2 = pinPoint(tip, -w * 0.5f, -h * 0.48f, angleDegrees)
                                val p3 = pinPoint(tip, -w * 0.5f, -h * 0.72f, angleDegrees)
                                cubicTo(p1.x, p1.y, p2.x, p2.y, p3.x, p3.y)
                                val p4 = pinPoint(tip, -w * 0.5f, -h * 1.02f, angleDegrees)
                                val p5 = pinPoint(tip, w * 0.5f, -h * 1.02f, angleDegrees)
                                val p6 = pinPoint(tip, w * 0.5f, -h * 0.72f, angleDegrees)
                                cubicTo(p4.x, p4.y, p5.x, p5.y, p6.x, p6.y)
                                val p7 = pinPoint(tip, w * 0.5f, -h * 0.48f, angleDegrees)
                                val p8 = pinPoint(tip, w * 0.12f, -h * 0.28f, angleDegrees)
                                cubicTo(p7.x, p7.y, p8.x, p8.y, tip.x, tip.y)
                                close()
                            }
                            drawPath(path, color)
                            if (trackingPointOutline) {
                                drawPath(path, Color.Black.copy(alpha = 0.9f * markerOpacity),
                                    style = Stroke(width = anchorPinOutline))
                            }
                            val head = pinPoint(tip, 0f, -h * 0.72f, angleDegrees)
                            drawCircle(Color(0xFF17212B).copy(alpha = markerOpacity),
                                radius = w * 0.16f, center = head)
                        }

                        fun drawTrackingLogo(center: Offset, color: Color) {
                            val radius = 5.2.dp.toPx() * pinScale
                            val stroke = 1.05.dp.toPx()
                            drawCircle(color, radius, center, style = Stroke(width = stroke))
                            val arm = radius * 1.55f
                            val gap = radius * 0.28f
                            drawLine(color, Offset(center.x - arm, center.y), Offset(center.x - gap, center.y), strokeWidth = stroke)
                            drawLine(color, Offset(center.x + gap, center.y), Offset(center.x + arm, center.y), strokeWidth = stroke)
                            drawLine(color, Offset(center.x, center.y - arm), Offset(center.x, center.y - gap), strokeWidth = stroke)
                            drawLine(color, Offset(center.x, center.y + gap), Offset(center.x, center.y + arm), strokeWidth = stroke)
                        }
                        fun drawExtrudedTrackingLogo(center: Offset, color: Color): Boolean {
                            val xAxis = anchorSegments.firstOrNull { it.colorArgb == 0xFFFF5252L } ?: return false
                            val yAxis = anchorSegments.firstOrNull { it.colorArgb == 0xFF69F0AEL } ?: return false
                            val zAxis = anchorSegments.firstOrNull { it.colorArgb == 0xFF448AFFL } ?: return false
                            val origin = center
                            fun unit(dx: Float, dy: Float): Offset {
                                val length = kotlin.math.hypot(dx.toDouble(), dy.toDouble()).toFloat().coerceAtLeast(0.001f)
                                return Offset(dx / length, dy / length)
                            }
                            val ux = unit((xAxis.endX - xAxis.startX) * coordinateScaleX * fitScale,
                                (xAxis.endY - xAxis.startY) * coordinateScaleY * fitScale)
                            val uy = unit((yAxis.endX - yAxis.startX) * coordinateScaleX * fitScale,
                                (yAxis.endY - yAxis.startY) * coordinateScaleY * fitScale)
                            val uz = unit((zAxis.endX - zAxis.startX) * coordinateScaleX * fitScale,
                                (zAxis.endY - zAxis.startY) * coordinateScaleY * fitScale)
                            val radius = 8.2.dp.toPx() * pinScale
                            val depth = 0.34f
                            val stroke = 1.35.dp.toPx() * pinScale
                            fun project(x: Float, y: Float, z: Float): Offset {
                                val xr = Math.toRadians(logoRotationX.toDouble())
                                val yr = Math.toRadians(logoRotationY.toDouble())
                                val zr = Math.toRadians(logoRotationZ.toDouble())
                                val y1 = y * kotlin.math.cos(xr).toFloat() - z * kotlin.math.sin(xr).toFloat()
                                val z1 = y * kotlin.math.sin(xr).toFloat() + z * kotlin.math.cos(xr).toFloat()
                                val x2 = x * kotlin.math.cos(yr).toFloat() + z1 * kotlin.math.sin(yr).toFloat()
                                val z2 = -x * kotlin.math.sin(yr).toFloat() + z1 * kotlin.math.cos(yr).toFloat()
                                val x3 = x2 * kotlin.math.cos(zr).toFloat() - y1 * kotlin.math.sin(zr).toFloat()
                                val y3 = x2 * kotlin.math.sin(zr).toFloat() + y1 * kotlin.math.cos(zr).toFloat()
                                val px = ux.x * x3 + uy.x * y3 + uz.x * z2 * depth
                                val py = ux.y * x3 + uy.y * y3 + uz.y * z2 * depth
                                return Offset(origin.x + px * radius, origin.y + py * radius)
                            }
                            fun ringPath(r: Float, z: Float): Path = Path().apply {
                                for (i in 0..40) {
                                    val angle = (i % 40) * (Math.PI * 2.0 / 40.0)
                                    val point = project(kotlin.math.cos(angle).toFloat() * r,
                                        kotlin.math.sin(angle).toFloat() * r, z)
                                    if (i == 0) moveTo(point.x, point.y) else lineTo(point.x, point.y)
                                }
                                close()
                            }
                            val frontZ = 0.18f
                            val backZ = -0.18f
                            val sideColor = color.copy(alpha = color.alpha * 0.42f)
                            listOf(1f, 0.70f).forEach { ringRadius ->
                                val front = (0 until 40).map { i ->
                                    val a = i * (Math.PI * 2.0 / 40.0)
                                    project(kotlin.math.cos(a).toFloat() * ringRadius, kotlin.math.sin(a).toFloat() * ringRadius, frontZ)
                                }
                                val back = (0 until 40).map { i ->
                                    val a = i * (Math.PI * 2.0 / 40.0)
                                    project(kotlin.math.cos(a).toFloat() * ringRadius, kotlin.math.sin(a).toFloat() * ringRadius, backZ)
                                }
                                for (i in 0 until 40 step 2) drawLine(sideColor, front[i], back[i], strokeWidth = stroke * 0.75f)
                                drawPath(ringPath(ringRadius, backZ), sideColor, style = Stroke(width = stroke * 0.8f))
                                drawPath(ringPath(ringRadius, frontZ), color, style = Stroke(width = stroke))
                            }
                            val arm = 1.42f
                            val gap = 0.30f
                            drawLine(color, project(-arm, 0f, frontZ), project(-gap, 0f, frontZ), strokeWidth = stroke)
                            drawLine(color, project(gap, 0f, frontZ), project(arm, 0f, frontZ), strokeWidth = stroke)
                            drawLine(color, project(0f, -arm, frontZ), project(0f, -gap, frontZ), strokeWidth = stroke)
                            drawLine(color, project(0f, gap, frontZ), project(0f, arm, frontZ), strokeWidth = stroke)
                            drawCircle(color, radius = stroke * 1.25f, center = project(0f, 0f, frontZ))
                            return true
                        }
                        fun drawTrackingMarker(tip: Offset, angleDegrees: Float, color: Color) {
                            if (trackingMarkerStyle == "LOGO") drawTrackingLogo(tip, color)
                            else drawTrackingPin(tip, angleDegrees, color)
                        }

                        val trackedMotion = motionObservations.filter { it.status == MotionTrackStatus.TRACKED }
                        if (trackingMarkerStyle == "LOGO") {
                            val objectCenter: Offset? = anchorSegments.firstOrNull()?.let { Offset(it.startX, it.startY) }
                                ?: if (planarBoundary.isNotEmpty()) {
                                    Offset(planarBoundary.map { it.x.toFloat() }.average().toFloat(),
                                        planarBoundary.map { it.y.toFloat() }.average().toFloat())
                                } else if (trackedMotion.isNotEmpty()) Offset(trackedMotion.first().x, trackedMotion.first().y)
                                else if (trackingPoints.isNotEmpty()) Offset(trackingPoints.first().x.toFloat(), trackingPoints.first().y.toFloat())
                                else Offset(bitmap.width * 0.5f, bitmap.height * 0.5f)
                            objectCenter?.let { centerPoint ->
                                val center = Offset(
                                    imageLeft + centerPoint.x * coordinateScaleX * fitScale,
                                    imageTop + centerPoint.y * coordinateScaleY * fitScale
                                )
                                if (!drawExtrudedTrackingLogo(center, visibleMarkerColor)) drawTrackingLogo(center, visibleMarkerColor)
                            }
                        } else {
                            trackedMotion.forEach { o ->
                                val tip = Offset(imageLeft + o.x * coordinateScaleX * fitScale, imageTop + o.y * coordinateScaleY * fitScale)
                                val base = if (o.pointId == selectedMotionPointId) Color(0xFF36E0B5) else trackingPointColor
                                drawTrackingMarker(tip, motionPinAngles[o.pointId] ?: 0f, base.copy(alpha = base.alpha * markerOpacity))
                            }
                            planarBoundary.forEach { p -> drawTrackingMarker(projectSurfacePoint(p), 0f, visibleMarkerColor) }
                            planarManualPoints.forEach { p -> drawTrackingMarker(projectSurfacePoint(p), 0f, Color(0xFF42E6A4)) }
                            trackingPoints.forEach { p -> drawTrackingMarker(Offset(imageLeft + p.x.toFloat() * coordinateScaleX * fitScale, imageTop + p.y.toFloat() * coordinateScaleY * fitScale), 0f, visibleMarkerColor) }
                            if (trackedMotion.isEmpty() && planarBoundary.isEmpty() && planarManualPoints.isEmpty() && trackingPoints.isEmpty()) {
                                anchorSegments.forEach { seg -> drawTrackingMarker(Offset(imageLeft + seg.startX * coordinateScaleX * fitScale, imageTop + seg.startY * coordinateScaleY * fitScale), 0f, Color(0xFFFFC857).copy(alpha = markerOpacity)) }
                            }
                        }
                    }
                }
            }

            if (showZoomLabel) {
                Text(
                    text = "${(transform.zoom * 100f).toInt()}%",
                    color = TextSecondary,
                    modifier = Modifier.align(Alignment.TopEnd)
                )
            }
        } else if (isLoading) {
            CircularProgressIndicator()
        } else {
            Text(
                text = "No frame loaded",
                color = TextSecondary
            )
        }
    }
}

private fun findMotionPointAt(
    position: Offset,
    bitmap: Bitmap,
    containerSize: IntSize,
    transform: ViewerTransform,
    observations: List<MotionTrackObservation>,
    motionPoints: List<MotionPoint>,
    trackingCoordinateWidth: Int,
    trackingCoordinateHeight: Int,
    hitRadiusPx: Float
): String? {
    val imagePosition = screenToImageCoordinates(position, bitmap, containerSize, transform) ?: return null
    val coordinateScaleX = if (trackingCoordinateWidth > 0) bitmap.width.toFloat() / trackingCoordinateWidth else 1f
    val coordinateScaleY = if (trackingCoordinateHeight > 0) bitmap.height.toFloat() / trackingCoordinateHeight else 1f
    val fitScale = min(
        containerSize.width.toFloat() / bitmap.width,
        containerSize.height.toFloat() / bitmap.height
    ) * transform.zoom
    if (fitScale <= 0f) return null

    // Before the first tracking pass there are no observations yet. Use the saved
    // seed positions so tapping an existing seed selects it instead of adding a copy.
    val candidates = motionPoints.map { point ->
        // LOST observations still carry the marker's last displayed coordinates.
        // Use them for hit testing so the visible red marker remains selectable.
        val displayedObservation = observations.firstOrNull { it.pointId == point.id }
        Triple(point.id, displayedObservation?.x ?: point.x, displayedObservation?.y ?: point.y)
    } + observations.filter { observation ->
        observation.status == MotionTrackStatus.TRACKED &&
            motionPoints.none { it.id == observation.pointId }
    }.map { Triple(it.pointId, it.x, it.y) }

    val nearest = candidates.minByOrNull { (_, x, y) ->
        val dx = x * coordinateScaleX - imagePosition.x
        val dy = y * coordinateScaleY - imagePosition.y
        dx * dx + dy * dy
    } ?: return null
    val dx = (nearest.second * coordinateScaleX - imagePosition.x) * fitScale
    val dy = (nearest.third * coordinateScaleY - imagePosition.y) * fitScale
    return nearest.first.takeIf { sqrt(dx * dx + dy * dy) <= hitRadiusPx }
}


private fun DrawScope.drawCircleSearchReticle(center: Offset, radius: Float, color: Color) {
    drawCircle(
        color = color.copy(alpha = color.alpha * 0.62f),
        radius = radius,
        center = center,
        style = Stroke(
            width = 0.75.dp.toPx(),
            pathEffect = PathEffect.dashPathEffect(floatArrayOf(5f, 5f), 0f)
        )
    )
    drawCircle(color, radius = 1.35.dp.toPx(), center = center)
}

private fun clampTransform(
    transform: ViewerTransform,
    bitmap: Bitmap?,
    containerSize: IntSize
): ViewerTransform {
    if (
        bitmap == null ||
        containerSize.width <= 0 ||
        containerSize.height <= 0
    ) {
        return transform
    }

    val imageWidth = bitmap.width.toFloat()
    val imageHeight = bitmap.height.toFloat()
    val containerWidth = containerSize.width.toFloat()
    val containerHeight = containerSize.height.toFloat()

    val fitScale = min(
        containerWidth / imageWidth,
        containerHeight / imageHeight
    )

    val fittedWidth = imageWidth * fitScale
    val fittedHeight = imageHeight * fitScale
    val scaledWidth = fittedWidth * transform.zoom
    val scaledHeight = fittedHeight * transform.zoom

    val maxPanX = max(0f, (scaledWidth - containerWidth) / 2f)
    val maxPanY = max(0f, (scaledHeight - containerHeight) / 2f)

    return transform.copy(
        zoom = transform.zoom.coerceIn(
            ViewerTransform.MIN_ZOOM,
            ViewerTransform.MAX_ZOOM
        ),
        panX = transform.panX.coerceIn(-maxPanX, maxPanX),
        panY = transform.panY.coerceIn(-maxPanY, maxPanY)
    )
}

private fun screenToImageCoordinates(
    position: Offset,
    bitmap: Bitmap,
    containerSize: IntSize,
    transform: ViewerTransform
): Offset? {
    if (containerSize.width <= 0 || containerSize.height <= 0) return null

    val imageWidth = bitmap.width.toFloat()
    val imageHeight = bitmap.height.toFloat()
    val containerWidth = containerSize.width.toFloat()
    val containerHeight = containerSize.height.toFloat()

    val fitScale = min(
        containerWidth / imageWidth,
        containerHeight / imageHeight
    )
    if (fitScale <= 0f) return null

    val fittedWidth = imageWidth * fitScale
    val fittedHeight = imageHeight * fitScale
    val baseLeft = (containerWidth - fittedWidth) / 2f
    val baseTop = (containerHeight - fittedHeight) / 2f

    val centerX = containerWidth / 2f
    val centerY = containerHeight / 2f

    val unscaledX =
        (position.x - centerX - transform.panX) / transform.zoom + centerX
    val unscaledY =
        (position.y - centerY - transform.panY) / transform.zoom + centerY

    val localX = unscaledX - baseLeft
    val localY = unscaledY - baseTop

    if (
        localX < 0f ||
        localY < 0f ||
        localX > fittedWidth ||
        localY > fittedHeight
    ) {
        return null
    }

    return Offset(
        x = (localX / fitScale).coerceIn(0f, imageWidth),
        y = (localY / fitScale).coerceIn(0f, imageHeight)
    )
}


/** Builds the same TrackStudio wordmark used on the home screen as a transparent image texture. */
private fun createTrackStudioLogoBitmap(): Bitmap {
    val bitmap = Bitmap.createBitmap(1200, 260, Bitmap.Config.ARGB_8888)
    val canvas = android.graphics.Canvas(bitmap)
    val paint = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply {
        typeface = android.graphics.Typeface.create("sans-serif-medium", android.graphics.Typeface.BOLD)
        textSize = 190f
        textAlign = android.graphics.Paint.Align.LEFT
        color = android.graphics.Color.WHITE
    }
    val track = "Track"
    val studio = "Studio"
    val trackWidth = paint.measureText(track)
    val studioWidth = paint.measureText(studio)
    val totalWidth = trackWidth + studioWidth
    val startX = (bitmap.width - totalWidth) * 0.5f
    val baseline = 195f
    canvas.drawText(track, startX, baseline, paint)
    paint.color = android.graphics.Color.rgb(79, 209, 197)
    canvas.drawText(studio, startX + trackWidth, baseline, paint)
    return bitmap
}
