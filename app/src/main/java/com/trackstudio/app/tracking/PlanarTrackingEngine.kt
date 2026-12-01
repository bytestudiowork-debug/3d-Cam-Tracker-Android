package com.trackstudio.app.tracking

import org.opencv.calib3d.Calib3d
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfDMatch
import org.opencv.core.MatOfKeyPoint
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.features2d.BFMatcher
import org.opencv.features2d.ORB
import org.opencv.imgproc.Imgproc
import kotlin.math.abs

/** Selectable feature backend for planar surface tracking. */
enum class PlanarTrackingMode {
    OPENCV,
    OPENCV_COLMAP_SIFT
}

data class PlanarPoint(val x: Double, val y: Double)

data class PlanarSurface(val boundary: List<PlanarPoint>) {
    init {
        require(boundary.size >= 3) { "A planar surface needs at least three boundary points." }
        require(boundary.all { it.x.isFinite() && it.y.isFinite() }) {
            "Surface coordinates must be finite."
        }
        require(abs(signedArea(boundary)) >= MINIMUM_SURFACE_AREA) {
            "The selected surface is too small or degenerate."
        }
    }

    companion object {
        private const val MINIMUM_SURFACE_AREA = 16.0

        fun rectangle(left: Double, top: Double, right: Double, bottom: Double): PlanarSurface {
            require(left.isFinite() && top.isFinite() && right.isFinite() && bottom.isFinite())
            require(right > left && bottom > top)
            return PlanarSurface(
                listOf(
                    PlanarPoint(left, top),
                    PlanarPoint(right, top),
                    PlanarPoint(right, bottom),
                    PlanarPoint(left, bottom)
                )
            )
        }

        private fun signedArea(points: List<PlanarPoint>): Double {
            return points.indices.sumOf { index ->
                val next = points[(index + 1) % points.size]
                points[index].x * next.y - next.x * points[index].y
            } * 0.5
        }
    }
}

data class PlanarTrackingResult(
    val frameIndex: Int,
    val boundary: List<PlanarPoint>,
    val inlierCount: Int,
    val matchCount: Int,
    val confidence: Float,
    val tracked: Boolean
)

/**
 * Sparse planar tracker. It keeps the selected-frame feature descriptors as anchors,
 * matches them against each later frame, and estimates a robust 2D projective transform.
 *
 * OPENCV uses ORB/Hamming matching. OPENCV_COLMAP_SIFT uses TrackStudio's native
 * COLMAP-derived SIFT extraction and RootSIFT/L2 descriptor convention. This deliberately
 * omits COLMAP mapping, triangulation, camera solving, and bundle adjustment.
 */
class PlanarTrackingEngine(
    private val mode: PlanarTrackingMode,
    private val maximumFeatures: Int = DEFAULT_MAXIMUM_FEATURES,
    private val ransacThresholdPx: Double = DEFAULT_RANSAC_THRESHOLD_PX
) : AutoCloseable {
    private val siftExtractor = AndroidSiftFeatureExtractor(maximumFeatures.coerceAtMost(MAXIMUM_SIFT_FEATURES))
    private val orb = ORB.create(maximumFeatures)
    private val matcher = BFMatcher.create(
        if (mode == PlanarTrackingMode.OPENCV_COLMAP_SIFT) Core.NORM_L2 else Core.NORM_HAMMING,
        false
    )

    private var referenceKeypoints: Array<org.opencv.core.KeyPoint> = emptyArray()
    private var referenceDescriptors: Mat? = null
    private var selectedSurface: PlanarSurface? = null
    private var frameWidth = 0
    private var frameHeight = 0
    private var lastFrameIndex = -1
    private var lastTrackedBoundary: List<PlanarPoint> = emptyList()

    init {
        require(maximumFeatures >= MINIMUM_MATCHES)
        require(ransacThresholdPx.isFinite() && ransacThresholdPx > 0.0)
    }

    @Synchronized
    fun initialize(frame: Mat, surface: PlanarSurface, frameIndex: Int = 0) {
        requireGrayFrame(frame)
        require(frameIndex >= 0)
        require(surface.boundary.all {
            it.x >= 0.0 && it.y >= 0.0 && it.x < frame.cols() && it.y < frame.rows()
        }) { "The selected surface must lie inside the current frame." }
        releaseReference()

        val keypoints = MatOfKeyPoint()
        val descriptors = Mat()
        try {
            detectPlanarFeatures(frame, surface.boundary, keypoints, descriptors)
            require(keypoints.rows() >= MINIMUM_MATCHES && descriptors.rows() >= MINIMUM_MATCHES) {
                "Not enough stable features were found inside the selected surface. Select a more textured area."
            }
            referenceKeypoints = keypoints.toArray()
            referenceDescriptors = descriptors.clone()
            selectedSurface = surface
            frameWidth = frame.cols()
            frameHeight = frame.rows()
            lastFrameIndex = frameIndex
            lastTrackedBoundary = surface.boundary.toList()
        } finally {
            keypoints.release()
            descriptors.release()
        }
    }

    @Synchronized
    fun trackNext(frame: Mat, frameIndex: Int): PlanarTrackingResult {
        requireGrayFrame(frame)
        val anchorDescriptors = checkNotNull(referenceDescriptors) {
            "Select a planar surface before tracking."
        }
        require(frameIndex > lastFrameIndex) { "Frame indices must increase during planar tracking." }
        require(frame.cols() == frameWidth && frame.rows() == frameHeight) {
            "Planar tracking frames must keep the same dimensions."
        }

        val currentKeypoints = MatOfKeyPoint()
        val currentDescriptors = Mat()
        // Detect only within the current surface footprint so unrelated background
        // features cannot dominate matching or consume the native SIFT feature budget.
        val rows = ArrayList<MatOfDMatch>()
        val sourcePoints = MatOfPoint2f()
        val targetPoints = MatOfPoint2f()
        val inlierMask = Mat()
        var homography: Mat? = null
        try {
            detectPlanarFeatures(frame, lastTrackedBoundary, currentKeypoints, currentDescriptors)
            if (currentDescriptors.rows() < MINIMUM_MATCHES) {
                lastFrameIndex = frameIndex
                return lostResult(frameIndex, 0, emptyList())
            }

            matcher.knnMatch(anchorDescriptors, currentDescriptors, rows, 2)
            val currentArray = currentKeypoints.toArray()
            val matches = rows.mapNotNull { row ->
                val pair = row.toArray()
                if (pair.size < 2) return@mapNotNull null
                val best = pair[0]
                val second = pair[1]
                if (best.queryIdx !in referenceKeypoints.indices ||
                    best.trainIdx !in currentArray.indices ||
                    best.distance >= 0.78f * second.distance
                ) return@mapNotNull null
                best
            }.distinctBy { it.trainIdx }

            if (matches.size < MINIMUM_MATCHES) {
                lastFrameIndex = frameIndex
                return lostResult(frameIndex, matches.size, emptyList())
            }

            sourcePoints.fromArray(*matches.map { match ->
                val point = referenceKeypoints[match.queryIdx].pt
                Point(point.x.toDouble(), point.y.toDouble())
            }.toTypedArray())
            targetPoints.fromArray(*matches.map { match ->
                val point = currentArray[match.trainIdx].pt
                Point(point.x.toDouble(), point.y.toDouble())
            }.toTypedArray())

            val estimatedHomography = Calib3d.findHomography(
                sourcePoints, targetPoints, Calib3d.RANSAC,
                ransacThresholdPx, inlierMask, RANSAC_MAX_ITERATIONS, RANSAC_CONFIDENCE
            )
            homography = estimatedHomography
            val matrix = DoubleArray(9)
            if (estimatedHomography.empty() || estimatedHomography.rows() != 3 || estimatedHomography.cols() != 3 ||
                estimatedHomography.get(0, 0, matrix) <= 0
            ) {
                lastFrameIndex = frameIndex
                return lostResult(frameIndex, matches.size, emptyList())
            }
            val transform = HomographyGeometryMath.fromMatrix(matrix)
            val maskBytes = ByteArray(inlierMask.total().toInt())
            val inliers = if (maskBytes.isNotEmpty() && inlierMask.get(0, 0, maskBytes) > 0) {
                maskBytes.indices.filter { (maskBytes[it].toInt() and 0xff) != 0 }
            } else emptyList()
            val minimumInliers = maxOf(MINIMUM_MATCHES, (matches.size * MINIMUM_INLIER_RATIO).toInt())
            if (transform == null || inliers.size < minimumInliers) {
                lastFrameIndex = frameIndex
                return lostResult(frameIndex, matches.size, emptyList())
            }

            val trackedBoundary = checkNotNull(selectedSurface).boundary.map { point ->
                val projected = HomographyGeometryMath.project(transform, point.x, point.y)
                    ?: run {
                        lastFrameIndex = frameIndex
                        return lostResult(frameIndex, matches.size, emptyList())
                    }
                PlanarPoint(projected[0], projected[1])
            }
            // Reject mathematically valid but physically implausible homographies. These
            // commonly occur when a repeated background texture wins the descriptor match.
            val originalArea = polygonArea(checkNotNull(selectedSurface).boundary)
            val projectedArea = polygonArea(trackedBoundary)
            val areaRatio = projectedArea / originalArea
            val withinFrame = trackedBoundary.all { point ->
                point.x.isFinite() && point.y.isFinite() &&
                    point.x >= -frame.cols() * 0.25 && point.x <= frame.cols() * 1.25 &&
                    point.y >= -frame.rows() * 0.25 && point.y <= frame.rows() * 1.25
            }
            if (!withinFrame || !areaRatio.isFinite() || areaRatio !in MIN_AREA_SCALE..MAX_AREA_SCALE) {
                lastFrameIndex = frameIndex
                return lostResult(frameIndex, matches.size, emptyList())
            }
            val confidence = (inliers.size.toFloat() / matches.size).coerceIn(0f, 1f)
            lastFrameIndex = frameIndex
            lastTrackedBoundary = trackedBoundary
            return PlanarTrackingResult(frameIndex, trackedBoundary, inliers.size, matches.size, confidence, true)
        } finally {
            rows.forEach { it.release() }
            currentKeypoints.release()
            currentDescriptors.release()
            sourcePoints.release()
            targetPoints.release()
            inlierMask.release()
            homography?.release()
        }
    }

    private fun polygonArea(points: List<PlanarPoint>): Double = abs(
        points.indices.sumOf { index ->
            val next = points[(index + 1) % points.size]
            points[index].x * next.y - next.x * points[index].y
        } * 0.5
    )

    private fun lostResult(frameIndex: Int, matches: Int, boundary: List<PlanarPoint>) =
        PlanarTrackingResult(frameIndex, lastTrackedBoundary.ifEmpty { boundary }, 0, matches, 0f, false)

    private fun detectPlanarFeatures(
        frame: Mat,
        boundary: List<PlanarPoint>,
        keypoints: MatOfKeyPoint,
        descriptors: Mat
    ) {
        val fullPolygon = MatOfPoint(*boundary.map { Point(it.x, it.y) }.toTypedArray())
        try {
            if (mode == PlanarTrackingMode.OPENCV_COLMAP_SIFT) {
                val bounds = Imgproc.boundingRect(fullPolygon)
                val left = bounds.x.coerceIn(0, frame.cols() - 1)
                val top = bounds.y.coerceIn(0, frame.rows() - 1)
                val right = (bounds.x + bounds.width).coerceIn(left + 1, frame.cols())
                val bottom = (bounds.y + bounds.height).coerceIn(top + 1, frame.rows())
                // Very small or fully off-frame polygons cannot produce a stable SIFT
                // pyramid. Return no features instead of entering native extraction.
                if (right - left < MINIMUM_SIFT_ROI_DIMENSION ||
                    bottom - top < MINIMUM_SIFT_ROI_DIMENSION
                ) {
                    keypoints.fromArray()
                    descriptors.release()
                    return
                }
                val region = frame.submat(Rect(left, top, right - left, bottom - top))
                val localMask = Mat.zeros(region.rows(), region.cols(), CvType.CV_8UC1)
                val localPolygon = MatOfPoint(*boundary.map {
                    Point(it.x - left, it.y - top)
                }.toTypedArray())
                val localKeypoints = MatOfKeyPoint()
                val localDescriptors = Mat()
                try {
                    Imgproc.fillPoly(localMask, listOf(localPolygon), Scalar(255.0))
                    siftExtractor.detectAndCompute(region, localMask, localKeypoints, localDescriptors)
                    val translated = localKeypoints.toArray().map { point ->
                        org.opencv.core.KeyPoint(
                            (point.pt.x + left).toFloat(), (point.pt.y + top).toFloat(), point.size,
                            point.angle, point.response, point.octave, point.class_id
                        )
                    }
                    keypoints.fromArray(*translated.toTypedArray())
                    localDescriptors.copyTo(descriptors)
                } finally {
                    region.release()
                    localMask.release()
                    localPolygon.release()
                    localKeypoints.release()
                    localDescriptors.release()
                }
            } else {
                val mask = Mat.zeros(frame.rows(), frame.cols(), CvType.CV_8UC1)
                try {
                    Imgproc.fillPoly(mask, listOf(fullPolygon), Scalar(255.0))
                    orb.detectAndCompute(frame, mask, keypoints, descriptors)
                } finally {
                    mask.release()
                }
            }
        } finally {
            fullPolygon.release()
        }
    }

    private fun requireGrayFrame(frame: Mat) {
        require(!frame.empty() && frame.type() == CvType.CV_8UC1) {
            "Planar tracking requires an 8-bit grayscale frame."
        }
    }

    @Synchronized
    fun reset() {
        releaseReference()
        selectedSurface = null
        referenceKeypoints = emptyArray()
        frameWidth = 0
        frameHeight = 0
        lastFrameIndex = -1
        lastTrackedBoundary = emptyList()
    }

    private fun releaseReference() {
        referenceDescriptors?.release()
        referenceDescriptors = null
    }

    override fun close() {
        reset()
        matcher.clear()
        orb.clear()
        siftExtractor.clear()
    }

    companion object {
        const val DEFAULT_MAXIMUM_FEATURES = 1400
        const val DEFAULT_RANSAC_THRESHOLD_PX = 3.5
        private const val MINIMUM_MATCHES = 4
        private const val MINIMUM_INLIER_RATIO = 0.25
        private const val RANSAC_MAX_ITERATIONS = 2000
        private const val RANSAC_CONFIDENCE = 0.995
        private const val MAXIMUM_SIFT_FEATURES = 1000
        private const val MINIMUM_SIFT_ROI_DIMENSION = 16
        private const val MIN_AREA_SCALE = 0.20
        private const val MAX_AREA_SCALE = 5.0
    }
}
