package com.trackstudio.app.planar

import com.trackstudio.app.motion.model.MotionPoint
import com.trackstudio.app.motion.model.MotionSearchMode
import com.trackstudio.app.motion.model.MotionTrackStatus
import com.trackstudio.app.motion.opencv.OpenCvMotionTrackingEngine
import com.trackstudio.app.tracking.PlanarPoint
import org.opencv.calib3d.Calib3d
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfByte
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point

/** Polygon-free planar tracking: selected circular targets feed a robust homography. */
data class PointBasedPlanarResult(
    val frameIndex: Int, val trackedPoints: List<PlanarPoint>, val inlierCount: Int,
    val selectedPointCount: Int, val confidence: Float, val homography: DoubleArray?, val tracked: Boolean
)

class PointBasedPlanarTracker(
    private val searchRadiusPx: Float = 36f,
    private val ransacThresholdPx: Double = 4.0,
    private val useColmapRecovery: Boolean = true
) : AutoCloseable {
    private val motionTracker = OpenCvMotionTrackingEngine(useColmapRecovery = useColmapRecovery)
    private var referencePoints: List<PlanarPoint> = emptyList()
    private var width = 0
    private var height = 0
    private var lastFrameIndex = -1
    private var initialized = false

    init {
        require(searchRadiusPx in 12f..240f)
        require(ransacThresholdPx.isFinite() && ransacThresholdPx > 0.0)
    }

    @Synchronized
    fun initialize(frame: Mat, selectedPoints: List<PlanarPoint>, frameIndex: Int = 0) {
        requireGrayFrame(frame)
        require(frameIndex >= 0)
        val points = selectedPoints.distinct()
        require(points.isNotEmpty()) { "Add at least one point before starting planar tracking." }
        require(points.all { it.x >= 0.0 && it.y >= 0.0 && it.x < frame.cols() && it.y < frame.rows() }) {
            "Every selected tracking point must lie inside the current frame."
        }
        referencePoints = points
        width = frame.cols()
        height = frame.rows()
        lastFrameIndex = frameIndex
        motionTracker.initialize(frame, points.mapIndexed { index, point ->
            MotionPoint(pointId(index), point.x.toFloat(), point.y.toFloat(), searchRadiusPx, MotionSearchMode.CIRCLE)
        }, frameIndex)
        initialized = true
    }

    @Synchronized
    fun trackNext(frame: Mat, frameIndex: Int): PointBasedPlanarResult {
        requireGrayFrame(frame)
        check(initialized) { "Add at least one Circle Search point before starting planar tracking." }
        require(frameIndex > lastFrameIndex) { "Frame indices must increase during planar tracking." }
        require(frame.cols() == width && frame.rows() == height) { "Planar tracking frames must keep the same dimensions." }
        lastFrameIndex = frameIndex
        val observations = motionTracker.trackNext(frame, frameIndex).observations.associateBy { it.pointId }
        val candidates = referencePoints.indices.mapNotNull { index ->
            val observation = observations[pointId(index)] ?: return@mapNotNull null
            if (observation.status != MotionTrackStatus.TRACKED) return@mapNotNull null
            Triple(Point(referencePoints[index].x, referencePoints[index].y),
                Point(observation.x.toDouble(), observation.y.toDouble()),
                PlanarPoint(observation.x.toDouble(), observation.y.toDouble()))
        }
        if (candidates.isEmpty()) return lostResult(frameIndex)

        // One to three selected features can still be tracked independently. A
        // planar homography is only estimated once four or more well-spread
        // correspondences are available; never invent extra user points.
        if (candidates.size < MINIMUM_POINTS) {
            return PointBasedPlanarResult(
                frameIndex = frameIndex,
                trackedPoints = candidates.map { it.third },
                inlierCount = candidates.size,
                selectedPointCount = referencePoints.size,
                confidence = (candidates.size.toFloat() / referencePoints.size).coerceIn(0f, 1f),
                homography = null,
                tracked = true
            )
        }
        val source = MatOfPoint2f(*candidates.map { it.first }.toTypedArray())
        val target = MatOfPoint2f(*candidates.map { it.second }.toTypedArray())
        val inlierMask = MatOfByte()
        var homography: Mat? = null
        try {
            homography = Calib3d.findHomography(source, target, Calib3d.RANSAC,
                ransacThresholdPx, inlierMask, RANSAC_MAX_ITERATIONS, RANSAC_CONFIDENCE)
            if (homography == null || homography.empty()) {
                return PointBasedPlanarResult(
                    frameIndex, candidates.map { it.third }, candidates.size,
                    referencePoints.size, (candidates.size.toFloat() / referencePoints.size).coerceIn(0f, 1f),
                    null, true
                )
            }
            val mask = inlierMask.toArray()
            val inlierIndices = mask.indices.filter { (mask[it].toInt() and 0xff) != 0 }
            if (inlierIndices.size < MINIMUM_POINTS) {
                return PointBasedPlanarResult(
                    frameIndex, candidates.map { it.third }, candidates.size,
                    referencePoints.size, (candidates.size.toFloat() / referencePoints.size).coerceIn(0f, 1f),
                    null, true
                )
            }
            val referenceInliers = inlierIndices.map { referencePoints[it] }
            val trackedInliers = inlierIndices.map { candidates[it].third }
            if (!hasSpread(referenceInliers) || !hasSpread(trackedInliers)) {
                return PointBasedPlanarResult(
                    frameIndex, candidates.map { it.third }, candidates.size,
                    referencePoints.size, (candidates.size.toFloat() / referencePoints.size).coerceIn(0f, 1f),
                    null, true
                )
            }
            val matrix = DoubleArray(9)
            if (homography.get(0, 0, matrix) < matrix.size || matrix.any { !it.isFinite() }) return lostResult(frameIndex)
            return PointBasedPlanarResult(frameIndex, trackedInliers, inlierIndices.size, referencePoints.size,
                (inlierIndices.size.toFloat() / referencePoints.size).coerceIn(0f, 1f), matrix, true)
        } finally {
            source.release(); target.release(); inlierMask.release(); homography?.release()
        }
    }

    private fun lostResult(frameIndex: Int) =
        PointBasedPlanarResult(frameIndex, emptyList(), 0, referencePoints.size, 0f, null, false)

    private fun hasSpread(points: List<PlanarPoint>): Boolean {
        if (points.size < MINIMUM_POINTS) return false
        val minX = points.minOf { it.x }; val maxX = points.maxOf { it.x }
        val minY = points.minOf { it.y }; val maxY = points.maxOf { it.y }
        if ((maxX - minX) * (maxY - minY) < MINIMUM_SPREAD_AREA) return false
        val origin = points.first()
        return points.drop(1).dropLast(1).any { a ->
            val b = points.last()
            kotlin.math.abs((a.x - origin.x) * (b.y - origin.y) -
                (a.y - origin.y) * (b.x - origin.x)) > MINIMUM_CROSS_PRODUCT
        }
    }

    private fun requireGrayFrame(frame: Mat) {
        require(!frame.empty() && frame.channels() == 1 && frame.depth() == CvType.CV_8U) {
            "Planar tracking expects a non-empty 8-bit grayscale frame."
        }
    }
    private fun pointId(index: Int) = "planar-selected-$index"

    @Synchronized
    override fun close() {
        motionTracker.close(); referencePoints = emptyList(); initialized = false; lastFrameIndex = -1
    }

    private companion object {
        const val MINIMUM_POINTS = 4
        const val MINIMUM_SPREAD_AREA = 64.0
        const val MINIMUM_CROSS_PRODUCT = 16.0
        const val RANSAC_MAX_ITERATIONS = 2_000
        const val RANSAC_CONFIDENCE = 0.995
    }
}
