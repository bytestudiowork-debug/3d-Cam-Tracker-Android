package com.trackstudio.app.planar

import org.opencv.calib3d.Calib3d
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfByte
import org.opencv.core.MatOfFloat
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.core.TermCriteria
import org.opencv.imgproc.Imgproc
import org.opencv.video.Video
import kotlin.math.abs
import kotlin.math.hypot

/** Image-space point. Coordinates are measured in source-frame pixels. */
data class SurfaceFeaturePoint(val x: Double, val y: Double) {
    init {
        require(x.isFinite() && y.isFinite()) { "Feature coordinates must be finite." }
    }
}

/** Polygon ROI selected by the user. The polygon is copied when the tracker initializes. */
data class SurfaceRegion(val vertices: List<SurfaceFeaturePoint>) {
    init {
        require(vertices.size >= 3) { "Select at least three polygon vertices." }
        require(abs(area(vertices)) >= MINIMUM_AREA) { "The selected surface is too small." }
    }

    companion object {
        private const val MINIMUM_AREA = 16.0

        internal fun area(points: List<SurfaceFeaturePoint>): Double =
            abs(points.indices.sumOf { i ->
                val a = points[i]
                val b = points[(i + 1) % points.size]
                a.x * b.y - b.x * a.y
            } * 0.5)
    }
}

/**
 * Result of one planar tracking step. Confidence is an inlier ratio, not a probability.
 * A lost result deliberately does not publish a guessed surface transform.
 */
data class MultiFeaturePlanarResult(
    val frameIndex: Int,
    val surface: SurfaceRegion,
    val trackedFeatureCount: Int,
    val detectedFeatureCount: Int,
    val confidence: Float,
    val tracked: Boolean
)

/** Selects the recovery implementation without changing either Motion Tracker engine. */
enum class PlanarTrackingVariant {
    OPENCV_ONLY,
    OPENCV_COLMAP
}

/**
 * Independent multi-feature planar tracker.
 *
 * POINT/CIRCLE Motion Tracker source is not modified or subclassed. This tracker uses a
 * distributed set of image features, forward/backward LK validation, robust homography
 * estimation, and feature replenishment constrained to the transformed polygon ROI.
 *
 * Frames must be 8-bit grayscale OpenCV Mats with constant dimensions. The caller retains
 * ownership of submitted frames; this class clones only its own previous-frame buffer.
 */
class MultiFeaturePlanarTracker(
    private val maximumFeatures: Int = DEFAULT_MAX_FEATURES,
    private val minimumFeatures: Int = DEFAULT_MINIMUM_FEATURES,
    private val minimumDistancePx: Double = DEFAULT_MINIMUM_DISTANCE_PX,
    private val ransacThresholdPx: Double = DEFAULT_RANSAC_THRESHOLD_PX,
    private val variant: PlanarTrackingVariant = PlanarTrackingVariant.OPENCV_ONLY
) : AutoCloseable {
    private var previousFrame: Mat? = null
    private var activePoints: List<Point> = emptyList()
    private var currentSurface: SurfaceRegion? = null
    private var width = 0
    private var height = 0
    private var lastFrameIndex = -1
    private var initialized = false
    private var lost = false
    private var lastColmapRecoveryFrame = -1
    private var colmapRecovery: ColmapSiftPlanarRecovery? = null

    init {
        require(maximumFeatures >= 4)
        require(minimumFeatures in 4..maximumFeatures)
        require(minimumDistancePx > 0.0 && minimumDistancePx.isFinite())
        require(ransacThresholdPx > 0.0 && ransacThresholdPx.isFinite())
    }

    /**
     * Initialize from a polygon and optional manually selected seed points.
     * Automatic detection fills the remaining feature quota inside the polygon.
     */
    @Synchronized
    fun initialize(
        frame: Mat,
        region: SurfaceRegion,
        manuallySelectedPoints: List<SurfaceFeaturePoint> = emptyList(),
        frameIndex: Int = 0
    ) {
        requireGrayFrame(frame)
        require(frameIndex >= 0)
        require(region.vertices.all { it.x >= 0.0 && it.y >= 0.0 && it.x < frame.cols() && it.y < frame.rows() }) {
            "The selected polygon must lie inside the frame."
        }
        require(manuallySelectedPoints.all { point ->
            point.x >= 0.0 && point.y >= 0.0 && point.x < frame.cols() && point.y < frame.rows() &&
                isInside(point, region.vertices)
        }) { "Every manual seed must lie inside the selected polygon and frame." }

        reset()
        val polygon = region.vertices.map { Point(it.x, it.y) }
        val mask = Mat.zeros(frame.rows(), frame.cols(), CvType.CV_8UC1)
        val polygonMat = MatOfPoint(*polygon.toTypedArray())
        val detected = MatOfPoint()
        try {
            Imgproc.fillPoly(mask, listOf(polygonMat), Scalar(255.0))
            val seeds = manuallySelectedPoints
                .distinctBy { "${it.x.toInt()}:${it.y.toInt()}" }
                .map { Point(it.x, it.y) }
                .toMutableList()
            val remaining = (maximumFeatures - seeds.size).coerceAtLeast(0)
            if (remaining > 0) {
                Imgproc.goodFeaturesToTrack(
                    frame, detected, remaining, CORNER_QUALITY_LEVEL, minimumDistancePx, mask
                )
                detected.toArray().forEach { candidate ->
                    if (seeds.none { distance(it, candidate) < minimumDistancePx }) seeds += candidate
                }
            }
            require(seeds.size >= minimumFeatures) {
                "Only ${seeds.size} usable features were found. Select a more textured surface or add manual points."
            }
            activePoints = seeds.take(maximumFeatures)
            currentSurface = SurfaceRegion(region.vertices.toList())
            width = frame.cols()
            height = frame.rows()
            lastFrameIndex = frameIndex
            previousFrame = frame.clone()
            initialized = true
            lost = false
            if (variant == PlanarTrackingVariant.OPENCV_COLMAP) {
                colmapRecovery = ColmapSiftPlanarRecovery().also { recovery ->
                    recovery.initialize(frame, region)
                }
            }
        } finally {
            mask.release()
            polygonMat.release()
            detected.release()
        }
    }

    @Synchronized
    fun trackNext(frame: Mat, frameIndex: Int): MultiFeaturePlanarResult {
        requireGrayFrame(frame)
        check(initialized) { "Initialize the planar tracker with a selected surface first." }
        require(frameIndex > lastFrameIndex) { "Frame indices must increase." }
        require(frame.cols() == width && frame.rows() == height) {
            "Tracking frame dimensions must remain unchanged."
        }
        lastFrameIndex = frameIndex
        val surface = checkNotNull(currentSurface)
        if (lost || activePoints.size < minimumFeatures) {
            return recoverOrLose(frame, frameIndex, surface)
        }

        val previous = checkNotNull(previousFrame)
        val oldPoints = activePoints
        val forwardInput = MatOfPoint2f(*oldPoints.toTypedArray())
        val forwardOutput = MatOfPoint2f()
        val forwardStatus = MatOfByte()
        val forwardErrors = MatOfFloat()
        val backwardInput = MatOfPoint2f()
        val backwardOutput = MatOfPoint2f()
        val backwardStatus = MatOfByte()
        val backwardErrors = MatOfFloat()
        val source = MatOfPoint2f()
        val target = MatOfPoint2f()
        val inlierMask = Mat()
        var homography: Mat? = null
        try {
            val criteria = TermCriteria(TermCriteria.COUNT or TermCriteria.EPS, LK_ITERATIONS, LK_EPSILON)
            val window = Size(LK_WINDOW_SIZE.toDouble(), LK_WINDOW_SIZE.toDouble())
            Video.calcOpticalFlowPyrLK(
                previous, frame, forwardInput, forwardOutput, forwardStatus, forwardErrors,
                window, LK_PYRAMID_LEVELS, criteria, 0, MIN_EIGEN_THRESHOLD
            )
            // OpenCV can leave LK output Mats unallocated when it cannot
            // estimate a frame (for example, a blank or abruptly changed frame).
            // Treat that as tracking loss and enter the normal recovery path.
            val forward = if (!forwardOutput.empty()) forwardOutput.toArray() else emptyArray()
            val statuses = if (!forwardStatus.empty()) forwardStatus.toArray() else ByteArray(0)
            val errors = if (!forwardErrors.empty()) forwardErrors.toArray() else FloatArray(0)
            val candidates = oldPoints.indices.mapNotNull { index ->
                val next = forward.getOrNull(index)
                val error = errors.getOrNull(index)
                if (statuses.getOrNull(index)?.toInt() == 1 && next != null &&
                    error != null && error.isFinite() && error <= MAX_LK_ERROR &&
                    next.x >= 0.0 && next.y >= 0.0 && next.x < width && next.y < height
                ) oldPoints[index] to next else null
            }
            if (candidates.size < minimumFeatures) {
                return recoverOrLose(frame, frameIndex, surface)
            }

            backwardInput.fromArray(*candidates.map { it.second }.toTypedArray())
            Video.calcOpticalFlowPyrLK(
                frame, previous, backwardInput, backwardOutput, backwardStatus, backwardErrors,
                window, LK_PYRAMID_LEVELS, criteria, 0, MIN_EIGEN_THRESHOLD
            )
            val returned = if (!backwardOutput.empty()) backwardOutput.toArray() else emptyArray()
            val backStatuses = if (!backwardStatus.empty()) backwardStatus.toArray() else ByteArray(0)
            val verified = candidates.filterIndexed { index, pair ->
                val back = returned.getOrNull(index)
                backStatuses.getOrNull(index)?.toInt() == 1 && back != null &&
                    distance(back, pair.first) <= MAX_FORWARD_BACKWARD_ERROR_PX
            }
            if (verified.size < minimumFeatures) {
                return recoverOrLose(frame, frameIndex, surface)
            }

            source.fromArray(*verified.map { it.first }.toTypedArray())
            target.fromArray(*verified.map { it.second }.toTypedArray())
            homography = Calib3d.findHomography(
                source, target, Calib3d.RANSAC, ransacThresholdPx,
                inlierMask, RANSAC_MAX_ITERATIONS, RANSAC_CONFIDENCE
            )
            if (homography == null || homography.empty()) {
                return recoverOrLose(frame, frameIndex, surface)
            }

            val inlierBytes = ByteArray(inlierMask.total().toInt())
            if (inlierMask.get(0, 0, inlierBytes) <= 0) {
                return recoverOrLose(frame, frameIndex, surface)
            }
            val inlierIndices = inlierBytes.indices.filter { (inlierBytes[it].toInt() and 0xff) != 0 }
            val minimumInliers = maxOf(minimumFeatures, (verified.size * MINIMUM_INLIER_RATIO).toInt())
            if (inlierIndices.size < minimumInliers ||
                !hasDistributedInliers(verified, inlierIndices, surface)
            ) {
                return recoverOrLose(frame, frameIndex, surface)
            }

            val projected = projectSurface(surface, homography)
            if (projected == null || !isPlausibleSurface(surface, projected)) {
                return recoverOrLose(frame, frameIndex, surface)
            }

            val inlierPoints = inlierIndices.mapNotNull { verified.getOrNull(it)?.second }
            val replenished = replenishFeatures(frame, projected, inlierPoints)
            advanceFrame(frame)
            currentSurface = projected
            activePoints = replenished
            lost = activePoints.size < minimumFeatures
            return if (lost) lostResult(frameIndex, projected) else MultiFeaturePlanarResult(
                frameIndex = frameIndex,
                surface = projected,
                trackedFeatureCount = inlierPoints.size,
                detectedFeatureCount = activePoints.size,
                confidence = (inlierPoints.size.toFloat() / verified.size).coerceIn(0f, 1f),
                tracked = true
            )
        } finally {
            forwardInput.release()
            forwardOutput.release()
            forwardStatus.release()
            forwardErrors.release()
            backwardInput.release()
            backwardOutput.release()
            backwardStatus.release()
            backwardErrors.release()
            source.release()
            target.release()
            inlierMask.release()
            homography?.release()
        }
    }

    /**
     * COLMAP recovery is attempted only after LK/RANSAC loses the surface. It matches the
     * immutable first-frame SIFT bank to the current frame, then estimates a fresh homography.
     * OpenCV-only mode deliberately reports loss instead of silently switching algorithms.
     */
    private fun recoverOrLose(
        frame: Mat,
        frameIndex: Int,
        fallbackSurface: SurfaceRegion
    ): MultiFeaturePlanarResult {
        val shouldAttemptRecovery = colmapRecovery != null &&
            (lastColmapRecoveryFrame < 0 ||
                frameIndex - lastColmapRecoveryFrame >= COLMAP_RECOVERY_RETRY_INTERVAL_FRAMES)
        val recovered = if (shouldAttemptRecovery) {
            lastColmapRecoveryFrame = frameIndex
            colmapRecovery?.recover(frame)?.takeIf { isPlausibleSurface(fallbackSurface, it.surface) }
        } else null
        advanceFrame(frame)
        if (recovered == null) {
            lost = true
            activePoints = emptyList()
            return lostResult(frameIndex, fallbackSurface)
        }
        currentSurface = recovered.surface
        activePoints = recovered.trackedPoints
        lost = activePoints.size < minimumFeatures
        return if (lost) {
            lostResult(frameIndex, recovered.surface)
        } else {
            MultiFeaturePlanarResult(
                frameIndex = frameIndex,
                surface = recovered.surface,
                trackedFeatureCount = recovered.trackedPoints.size,
                detectedFeatureCount = recovered.trackedPoints.size,
                confidence = recovered.confidence,
                tracked = true
            )
        }
    }

    private fun replenishFeatures(frame: Mat, region: SurfaceRegion, retained: List<Point>): List<Point> {
        val mask = Mat.zeros(frame.rows(), frame.cols(), CvType.CV_8UC1)
        val polygon = MatOfPoint(*region.vertices.map { Point(it.x, it.y) }.toTypedArray())
        val detected = MatOfPoint()
        try {
            Imgproc.fillPoly(mask, listOf(polygon), Scalar(255.0))
            val quota = (maximumFeatures - retained.size).coerceAtLeast(0)
            if (quota == 0) return retained.take(maximumFeatures)
            Imgproc.goodFeaturesToTrack(frame, detected, quota, CORNER_QUALITY_LEVEL, minimumDistancePx, mask)
            val next = retained.toMutableList()
            detected.toArray().forEach { candidate ->
                if (next.size < maximumFeatures &&
                    next.none { distance(it, candidate) < minimumDistancePx }
                ) next += candidate
            }
            return next
        } finally {
            mask.release()
            polygon.release()
            detected.release()
        }
    }

    private fun projectSurface(surface: SurfaceRegion, homography: Mat): SurfaceRegion? {
        val input = MatOfPoint2f(*surface.vertices.map { Point(it.x, it.y) }.toTypedArray())
        val output = MatOfPoint2f()
        try {
            CorePerspective.transform(input, output, homography)
            val points = output.toArray().map { SurfaceFeaturePoint(it.x, it.y) }
            if (points.size != surface.vertices.size || points.any { !it.x.isFinite() || !it.y.isFinite() }) return null
            return runCatching { SurfaceRegion(points) }.getOrNull()
        } finally {
            input.release()
            output.release()
        }
    }

    private fun isPlausibleSurface(previous: SurfaceRegion, next: SurfaceRegion): Boolean =
        PlanarSurfaceValidator.isPlausible(previous, next, width, height)

    private fun hasDistributedInliers(
        matches: List<Pair<Point, Point>>,
        inlierIndices: List<Int>,
        region: SurfaceRegion
    ): Boolean {
        val inliers = inlierIndices.mapNotNull { matches.getOrNull(it)?.first }
        if (inliers.size < minimumFeatures) return false
        val minX = region.vertices.minOf { it.x }
        val maxX = region.vertices.maxOf { it.x }
        val minY = region.vertices.minOf { it.y }
        val maxY = region.vertices.maxOf { it.y }
        val inlierMinX = inliers.minOf { it.x }
        val inlierMaxX = inliers.maxOf { it.x }
        val inlierMinY = inliers.minOf { it.y }
        val inlierMaxY = inliers.maxOf { it.y }
        val roiWidth = (maxX - minX).coerceAtLeast(1.0)
        val roiHeight = (maxY - minY).coerceAtLeast(1.0)
        return inlierMaxX - inlierMinX >= roiWidth * MINIMUM_INLIER_SPREAD_RATIO &&
            inlierMaxY - inlierMinY >= roiHeight * MINIMUM_INLIER_SPREAD_RATIO
    }

    private fun lostResult(frameIndex: Int, surface: SurfaceRegion) = MultiFeaturePlanarResult(
        frameIndex = frameIndex,
        surface = surface,
        trackedFeatureCount = 0,
        detectedFeatureCount = activePoints.size,
        confidence = 0f,
        tracked = false
    )

    private fun advanceFrame(frame: Mat) {
        previousFrame?.release()
        previousFrame = frame.clone()
    }

    private fun requireGrayFrame(frame: Mat) {
        require(!frame.empty() && frame.type() == CvType.CV_8UC1) {
            "Planar tracking requires a non-empty 8-bit grayscale frame."
        }
    }

    @Synchronized
    fun reset() {
        previousFrame?.release()
        previousFrame = null
        colmapRecovery?.close()
        colmapRecovery = null
        activePoints = emptyList()
        currentSurface = null
        width = 0
        height = 0
        lastFrameIndex = -1
        initialized = false
        lost = false
        lastColmapRecoveryFrame = -1
    }

    override fun close() = reset()

    private fun isInside(point: SurfaceFeaturePoint, polygon: List<SurfaceFeaturePoint>): Boolean {
        var inside = false
        var j = polygon.lastIndex
        for (i in polygon.indices) {
            val a = polygon[i]
            val b = polygon[j]
            val cross = (point.x - a.x) * (b.y - a.y) - (point.y - a.y) * (b.x - a.x)
            val withinSegment = point.x >= minOf(a.x, b.x) - 1e-6 &&
                point.x <= maxOf(a.x, b.x) + 1e-6 &&
                point.y >= minOf(a.y, b.y) - 1e-6 &&
                point.y <= maxOf(a.y, b.y) + 1e-6
            if (kotlin.math.abs(cross) <= 1e-6 && withinSegment) return true
            if ((a.y > point.y) != (b.y > point.y) &&
                point.x < (b.x - a.x) * (point.y - a.y) / (b.y - a.y) + a.x
            ) inside = !inside
            j = i
        }
        return inside
    }

    private fun distance(a: Point, b: Point): Double = hypot(a.x - b.x, a.y - b.y)

    private object CorePerspective {
        fun transform(source: MatOfPoint2f, destination: MatOfPoint2f, homography: Mat) {
            org.opencv.core.Core.perspectiveTransform(source, destination, homography)
        }
    }

    private companion object {
        const val DEFAULT_MAX_FEATURES = 180
        const val DEFAULT_MINIMUM_FEATURES = 6
        const val DEFAULT_MINIMUM_DISTANCE_PX = 8.0
        const val DEFAULT_RANSAC_THRESHOLD_PX = 3.0
        const val CORNER_QUALITY_LEVEL = 0.01
        const val LK_WINDOW_SIZE = 21
        const val LK_PYRAMID_LEVELS = 3
        const val LK_ITERATIONS = 30
        const val LK_EPSILON = 0.01
        const val MIN_EIGEN_THRESHOLD = 1e-4
        const val MAX_LK_ERROR = 40f
        const val MAX_FORWARD_BACKWARD_ERROR_PX = 1.5
        const val RANSAC_MAX_ITERATIONS = 2000
        const val RANSAC_CONFIDENCE = 0.995
        const val MINIMUM_INLIER_RATIO = 0.35
        const val MINIMUM_INLIER_SPREAD_RATIO = 0.18
        const val COLMAP_RECOVERY_RETRY_INTERVAL_FRAMES = 5
    }
}
