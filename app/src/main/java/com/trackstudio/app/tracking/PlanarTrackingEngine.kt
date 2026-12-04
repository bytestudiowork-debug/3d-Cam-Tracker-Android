package com.trackstudio.app.tracking

import org.opencv.calib3d.Calib3d
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfByte
import org.opencv.core.MatOfDMatch
import org.opencv.core.MatOfFloat
import org.opencv.core.MatOfKeyPoint
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.core.TermCriteria
import org.opencv.features2d.BFMatcher
import org.opencv.features2d.ORB
import org.opencv.imgproc.Imgproc
import org.opencv.video.Video
import kotlin.math.abs
import kotlin.math.hypot

/** Selectable descriptor backend used for periodic planar verification and recovery. */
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

        /** Derive an ROI from user-selected points; no polygon drawing is required. */
        fun fromPoints(points: List<PlanarPoint>): PlanarSurface {
            val sorted = points.distinct().sortedWith(compareBy<PlanarPoint> { it.x }.thenBy { it.y })
            require(sorted.size >= 4) { "Select at least four points across the surface." }
            fun cross(o: PlanarPoint, a: PlanarPoint, b: PlanarPoint): Double =
                (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
            val lower = mutableListOf<PlanarPoint>()
            for (point in sorted) {
                while (lower.size >= 2 && cross(lower[lower.lastIndex - 1], lower.last(), point) <= 0.0) {
                    lower.removeAt(lower.lastIndex)
                }
                lower += point
            }
            val upper = mutableListOf<PlanarPoint>()
            for (point in sorted.asReversed()) {
                while (upper.size >= 2 && cross(upper[upper.lastIndex - 1], upper.last(), point) <= 0.0) {
                    upper.removeAt(upper.lastIndex)
                }
                upper += point
            }
            val hull = lower.dropLast(1) + upper.dropLast(1)
            require(hull.size >= 3) { "Spread the points across the surface; they must not be collinear." }
            return PlanarSurface(hull)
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
 * Motion-based planar tracker.
 *
 * Lucas-Kanade tracks a cloud of points from the last accepted frame to the next frame.
 * RANSAC estimates the frame-to-frame homography and moves the four selected corners.
 * ORB (OpenCV mode) or native COLMAP-derived SIFT descriptors periodically verify the
 * accumulated motion against the original selection and recover when optical flow weakens.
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
    private var previousFrame: Mat? = null
    private var activePoints: List<Point> = emptyList()
    private var frameWidth = 0
    private var frameHeight = 0
    private var lastProcessedFrameIndex = -1
    private var lastTrackedBoundary: List<PlanarPoint> = emptyList()

    init {
        require(maximumFeatures >= MINIMUM_MATCHES)
        require(ransacThresholdPx.isFinite() && ransacThresholdPx > 0.0)
    }

    private data class Estimate(
        val boundary: List<PlanarPoint>,
        val points: List<Point>,
        val inlierCount: Int,
        val matchCount: Int,
        val confidence: Float
    )

    @Synchronized
    fun initialize(frame: Mat, surface: PlanarSurface, frameIndex: Int = 0) {
        requireGrayFrame(frame)
        require(frameIndex >= 0)
        require(surface.boundary.all {
            it.x >= 0.0 && it.y >= 0.0 && it.x < frame.cols() && it.y < frame.rows()
        }) { "The selected surface must lie inside the current frame." }
        reset()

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
            lastProcessedFrameIndex = frameIndex
            lastTrackedBoundary = surface.boundary.toList()
            activePoints = referenceKeypoints
                .asSequence()
                .map { Point(it.pt.x.toDouble(), it.pt.y.toDouble()) }
                .take(MAX_ACTIVE_POINTS)
                .toList()
            previousFrame = frame.clone()
        } finally {
            keypoints.release()
            descriptors.release()
        }
    }

    @Synchronized
    fun trackNext(frame: Mat, frameIndex: Int): PlanarTrackingResult {
        requireGrayFrame(frame)
        check(referenceDescriptors != null && previousFrame != null && selectedSurface != null) {
            "Select a planar surface before tracking."
        }
        require(frameIndex > lastProcessedFrameIndex) { "Frame indices must increase during planar tracking." }
        require(frame.cols() == frameWidth && frame.rows() == frameHeight) {
            "Planar tracking frames must keep the same dimensions."
        }
        lastProcessedFrameIndex = frameIndex

        val lkEstimate = estimateWithOpticalFlow(frame)
        val shouldVerify = lkEstimate == null ||
            frameIndex % DESCRIPTOR_VERIFY_INTERVAL_FRAMES == 0 ||
            (lkEstimate?.points?.size ?: 0) < MIN_POINTS_BEFORE_REVERIFY
        val descriptorEstimate = if (shouldVerify) {
            runCatching {
                estimateWithDescriptors(frame, lkEstimate?.boundary ?: lastTrackedBoundary)
            }.getOrNull()
        } else null

        val selectedEstimate = when {
            descriptorEstimate != null && lkEstimate == null -> descriptorEstimate
            descriptorEstimate != null && lkEstimate != null -> {
                val correction = meanCornerDistance(descriptorEstimate.boundary, lkEstimate.boundary)
                val maximumCorrection = hypot(frame.cols().toDouble(), frame.rows().toDouble()) *
                    MAX_DESCRIPTOR_CORRECTION_DIAGONAL_RATIO
                if (correction <= maximumCorrection ||
                    (descriptorEstimate.confidence >= STRONG_DESCRIPTOR_CONFIDENCE &&
                        descriptorEstimate.confidence > lkEstimate.confidence + DESCRIPTOR_CONFIDENCE_ADVANTAGE)
                ) descriptorEstimate else lkEstimate
            }
            else -> lkEstimate
        } ?: return lostResult(frameIndex, 0)

        val nextPoints = if (
            selectedEstimate.points.size < MIN_POINTS_BEFORE_REVERIFY ||
            frameIndex % FEATURE_RESEED_INTERVAL_FRAMES == 0
        ) {
            reseedPoints(frame, selectedEstimate.boundary, selectedEstimate.points)
        } else selectedEstimate.points

        previousFrame?.release()
        previousFrame = frame.clone()
        activePoints = nextPoints.take(MAX_ACTIVE_POINTS)
        lastTrackedBoundary = selectedEstimate.boundary
        return PlanarTrackingResult(
            frameIndex = frameIndex,
            boundary = lastTrackedBoundary,
            inlierCount = selectedEstimate.inlierCount,
            matchCount = selectedEstimate.matchCount,
            confidence = selectedEstimate.confidence,
            tracked = true
        )
    }

    private fun estimateWithOpticalFlow(frame: Mat): Estimate? {
        val previous = previousFrame ?: return null
        val source = activePoints
        if (source.size < MINIMUM_MATCHES) return null

        val input = MatOfPoint2f(*source.toTypedArray())
        val output = MatOfPoint2f()
        val forwardStatus = MatOfByte()
        val forwardErrors = MatOfFloat()
        val backwardInput = MatOfPoint2f()
        val backwardOutput = MatOfPoint2f()
        val backwardStatus = MatOfByte()
        val backwardErrors = MatOfFloat()
        val sourcePoints = MatOfPoint2f()
        val targetPoints = MatOfPoint2f()
        val inlierMask = Mat()
        var homography: Mat? = null
        try {
            Video.calcOpticalFlowPyrLK(
                previous, frame, input, output, forwardStatus, forwardErrors,
                Size(LK_WINDOW_SIZE.toDouble(), LK_WINDOW_SIZE.toDouble()), LK_PYRAMID_LEVELS,
                TermCriteria(TermCriteria.COUNT or TermCriteria.EPS, 30, 0.01), 0, 1e-4
            )
            val next = if (!output.empty()) output.toArray() else emptyArray()
            val statuses = if (!forwardStatus.empty()) forwardStatus.toArray() else ByteArray(0)
            val errors = if (!forwardErrors.empty()) forwardErrors.toArray() else FloatArray(0)
            val candidates = ArrayList<Pair<Point, Point>>()
            source.forEachIndexed { index, old ->
                val current = next.getOrNull(index)
                val error = errors.getOrNull(index)
                if (statuses.getOrNull(index)?.toInt() == 1 && current != null &&
                    error != null && error.isFinite() && error <= MAX_LK_PATCH_ERROR &&
                    current.x >= 0.0 && current.y >= 0.0 &&
                    current.x < frame.cols().toDouble() && current.y < frame.rows().toDouble()
                ) candidates += old to current
            }
            if (candidates.size < MINIMUM_MATCHES) return null

            backwardInput.fromArray(*candidates.map { it.second }.toTypedArray())
            Video.calcOpticalFlowPyrLK(
                frame, previous, backwardInput, backwardOutput, backwardStatus, backwardErrors,
                Size(LK_WINDOW_SIZE.toDouble(), LK_WINDOW_SIZE.toDouble()), LK_PYRAMID_LEVELS,
                TermCriteria(TermCriteria.COUNT or TermCriteria.EPS, 30, 0.01), 0, 1e-4
            )
            val returned = if (!backwardOutput.empty()) backwardOutput.toArray() else emptyArray()
            val backStatus = if (!backwardStatus.empty()) backwardStatus.toArray() else ByteArray(0)
            val accepted = ArrayList<Pair<Point, Point>>()
            candidates.forEachIndexed { index, pair ->
                val back = returned.getOrNull(index)
                if (backStatus.getOrNull(index)?.toInt() == 1 && back != null &&
                    hypot(back.x - pair.first.x, back.y - pair.first.y) <= MAX_FORWARD_BACKWARD_ERROR_PX
                ) accepted += pair
            }
            if (accepted.size < MINIMUM_MATCHES) return null

            sourcePoints.fromArray(*accepted.map { it.first }.toTypedArray())
            targetPoints.fromArray(*accepted.map { it.second }.toTypedArray())
            val estimated = Calib3d.findHomography(
                sourcePoints, targetPoints, Calib3d.RANSAC,
                ransacThresholdPx, inlierMask, RANSAC_MAX_ITERATIONS, RANSAC_CONFIDENCE
            )
            homography = estimated
            val transform = readHomography(estimated) ?: return null
            val inliers = readInliers(inlierMask)
            val minimumInliers = maxOf(MINIMUM_MATCHES, (accepted.size * MINIMUM_LK_INLIER_RATIO).toInt())
            if (inliers.size < minimumInliers) return null

            val boundary = projectBoundary(lastTrackedBoundary, transform) ?: return null
            if (!isValidBoundary(boundary, lastTrackedBoundary, frame, MIN_FRAME_AREA_RATIO, MAX_FRAME_AREA_RATIO)) {
                return null
            }
            val inlierPoints = inliers.mapNotNull { accepted.getOrNull(it)?.second }
            if (inlierPoints.size < MINIMUM_MATCHES) return null
            return Estimate(
                boundary = boundary,
                points = inlierPoints,
                inlierCount = inliers.size,
                matchCount = accepted.size,
                confidence = (inliers.size.toFloat() / accepted.size).coerceIn(0f, 1f)
            )
        } finally {
            input.release()
            output.release()
            forwardStatus.release()
            forwardErrors.release()
            backwardInput.release()
            backwardOutput.release()
            backwardStatus.release()
            backwardErrors.release()
            sourcePoints.release()
            targetPoints.release()
            inlierMask.release()
            homography?.release()
        }
    }

    private fun estimateWithDescriptors(frame: Mat, searchBoundary: List<PlanarPoint>): Estimate? {
        val anchorDescriptors = referenceDescriptors ?: return null
        val currentKeypoints = MatOfKeyPoint()
        val currentDescriptors = Mat()
        val rows = ArrayList<MatOfDMatch>()
        val sourcePoints = MatOfPoint2f()
        val targetPoints = MatOfPoint2f()
        val inlierMask = Mat()
        var homography: Mat? = null
        try {
            detectPlanarFeatures(frame, searchBoundary, currentKeypoints, currentDescriptors)
            if (currentDescriptors.rows() < MINIMUM_MATCHES) return null

            matcher.knnMatch(anchorDescriptors, currentDescriptors, rows, 2)
            val currentArray = currentKeypoints.toArray()
            val matches = rows.mapNotNull { row ->
                val pair = row.toArray()
                if (pair.size < 2) return@mapNotNull null
                val best = pair[0]
                val second = pair[1]
                if (best.queryIdx !in referenceKeypoints.indices ||
                    best.trainIdx !in currentArray.indices ||
                    best.distance >= DESCRIPTOR_RATIO_THRESHOLD * second.distance
                ) return@mapNotNull null
                best
            }.distinctBy { it.trainIdx }
            if (matches.size < MINIMUM_MATCHES) return null

            sourcePoints.fromArray(*matches.map { match ->
                val point = referenceKeypoints[match.queryIdx].pt
                Point(point.x.toDouble(), point.y.toDouble())
            }.toTypedArray())
            targetPoints.fromArray(*matches.map { match ->
                val point = currentArray[match.trainIdx].pt
                Point(point.x.toDouble(), point.y.toDouble())
            }.toTypedArray())

            val estimated = Calib3d.findHomography(
                sourcePoints, targetPoints, Calib3d.RANSAC,
                ransacThresholdPx, inlierMask, RANSAC_MAX_ITERATIONS, RANSAC_CONFIDENCE
            )
            homography = estimated
            val transform = readHomography(estimated) ?: return null
            val inliers = readInliers(inlierMask)
            val minimumInliers = maxOf(MINIMUM_MATCHES, (matches.size * MINIMUM_DESCRIPTOR_INLIER_RATIO).toInt())
            if (inliers.size < minimumInliers) return null

            val originalBoundary = checkNotNull(selectedSurface).boundary
            val boundary = projectBoundary(originalBoundary, transform) ?: return null
            if (!isValidBoundary(boundary, originalBoundary, frame, MIN_REFERENCE_AREA_RATIO, MAX_REFERENCE_AREA_RATIO)) {
                return null
            }
            val inlierPoints = inliers.mapNotNull { index ->
                val match = matches.getOrNull(index) ?: return@mapNotNull null
                val point = currentArray[match.trainIdx].pt
                Point(point.x.toDouble(), point.y.toDouble())
            }
            if (inlierPoints.size < MINIMUM_MATCHES) return null
            return Estimate(
                boundary = boundary,
                points = inlierPoints,
                inlierCount = inliers.size,
                matchCount = matches.size,
                confidence = (inliers.size.toFloat() / matches.size).coerceIn(0f, 1f)
            )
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

    private fun readHomography(matrix: Mat): HomographyTransform? {
        if (matrix.empty() || matrix.rows() != 3 || matrix.cols() != 3) return null
        val values = DoubleArray(9)
        if (matrix.get(0, 0, values) <= 0) return null
        return HomographyGeometryMath.fromMatrix(values)
    }

    private fun readInliers(mask: Mat): List<Int> {
        if (mask.empty()) return emptyList()
        val values = ByteArray(mask.total().toInt())
        if (mask.get(0, 0, values) <= 0) return emptyList()
        return values.indices.filter { (values[it].toInt() and 0xff) != 0 }
    }

    private fun projectBoundary(
        boundary: List<PlanarPoint>,
        transform: HomographyTransform
    ): List<PlanarPoint>? {
        val projected = boundary.map { point ->
            val value = HomographyGeometryMath.project(transform, point.x, point.y) ?: return null
            PlanarPoint(value[0], value[1])
        }
        return projected.takeIf { it.size == boundary.size }
    }

    private fun isValidBoundary(
        boundary: List<PlanarPoint>,
        baseBoundary: List<PlanarPoint>,
        frame: Mat,
        minimumAreaRatio: Double,
        maximumAreaRatio: Double
    ): Boolean {
        if (boundary.size < 3 || boundary.any { !it.x.isFinite() || !it.y.isFinite() }) return false
        if (!isSimplePolygon(boundary)) return false
        val baseArea = polygonArea(baseBoundary)
        val nextArea = polygonArea(boundary)
        val ratio = nextArea / baseArea
        if (!ratio.isFinite() || ratio !in minimumAreaRatio..maximumAreaRatio) return false
        if (minimumAreaRatio == MIN_FRAME_AREA_RATIO &&
            meanCornerDistance(boundary, baseBoundary) >
            hypot(frame.cols().toDouble(), frame.rows().toDouble()) * MAX_FRAME_CORNER_SHIFT_DIAGONAL_RATIO
        ) return false
        return boundary.all { point ->
            point.x >= -frame.cols() * MAX_BOUNDARY_FRAME_MARGIN &&
                point.x <= frame.cols() * (1.0 + MAX_BOUNDARY_FRAME_MARGIN) &&
                point.y >= -frame.rows() * MAX_BOUNDARY_FRAME_MARGIN &&
                point.y <= frame.rows() * (1.0 + MAX_BOUNDARY_FRAME_MARGIN)
        }
    }

    private fun isSimplePolygon(points: List<PlanarPoint>): Boolean {
        if (points.size < 3) return false
        for (index in points.indices) {
            val next = points[(index + 1) % points.size]
            if (hypot(next.x - points[index].x, next.y - points[index].y) < MINIMUM_EDGE_LENGTH_PX) {
                return false
            }
        }
        for (firstIndex in points.indices) {
            val firstNext = (firstIndex + 1) % points.size
            for (secondIndex in firstIndex + 1 until points.size) {
                val secondNext = (secondIndex + 1) % points.size
                if (firstIndex == secondIndex || firstNext == secondIndex || secondNext == firstIndex) continue
                if (segmentsIntersect(
                    points[firstIndex], points[firstNext],
                    points[secondIndex], points[secondNext]
                )) return false
            }
        }
        return true
    }

    private fun segmentsIntersect(
        a: PlanarPoint, b: PlanarPoint, c: PlanarPoint, d: PlanarPoint
    ): Boolean {
        fun orientation(p: PlanarPoint, q: PlanarPoint, r: PlanarPoint): Double =
            (q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x)
        fun onSegment(p: PlanarPoint, q: PlanarPoint, r: PlanarPoint): Boolean =
            q.x in minOf(p.x, r.x)..maxOf(p.x, r.x) &&
                q.y in minOf(p.y, r.y)..maxOf(p.y, r.y)
        val o1 = orientation(a, b, c)
        val o2 = orientation(a, b, d)
        val o3 = orientation(c, d, a)
        val o4 = orientation(c, d, b)
        if ((o1 > GEOMETRY_EPSILON && o2 < -GEOMETRY_EPSILON ||
                o1 < -GEOMETRY_EPSILON && o2 > GEOMETRY_EPSILON) &&
            (o3 > GEOMETRY_EPSILON && o4 < -GEOMETRY_EPSILON ||
                o3 < -GEOMETRY_EPSILON && o4 > GEOMETRY_EPSILON)
        ) return true
        return (abs(o1) <= GEOMETRY_EPSILON && onSegment(a, c, b)) ||
            (abs(o2) <= GEOMETRY_EPSILON && onSegment(a, d, b)) ||
            (abs(o3) <= GEOMETRY_EPSILON && onSegment(c, a, d)) ||
            (abs(o4) <= GEOMETRY_EPSILON && onSegment(c, b, d))
    }

    private fun polygonArea(points: List<PlanarPoint>): Double = abs(
        points.indices.sumOf { index ->
            val next = points[(index + 1) % points.size]
            points[index].x * next.y - next.x * points[index].y
        } * 0.5
    )

    private fun meanCornerDistance(first: List<PlanarPoint>, second: List<PlanarPoint>): Double {
        if (first.size != second.size || first.isEmpty()) return Double.POSITIVE_INFINITY
        return first.indices.sumOf { index ->
            hypot(first[index].x - second[index].x, first[index].y - second[index].y)
        } / first.size
    }

    private fun reseedPoints(
        frame: Mat,
        boundary: List<PlanarPoint>,
        existing: List<Point>
    ): List<Point> {
        val keypoints = MatOfKeyPoint()
        val descriptors = Mat()
        return try {
            detectPlanarFeatures(frame, boundary, keypoints, descriptors)
            val merged = existing.toMutableList()
            val minimumSpacingSquared = MIN_RESEED_SPACING_PX * MIN_RESEED_SPACING_PX
            keypoints.toArray()
                .sortedByDescending { it.response }
                .forEach { keypoint ->
                    if (merged.size >= MAX_ACTIVE_POINTS) return@forEach
                    val candidate = Point(keypoint.pt.x.toDouble(), keypoint.pt.y.toDouble())
                    val separated = merged.none { old ->
                        val dx = old.x - candidate.x
                        val dy = old.y - candidate.y
                        dx * dx + dy * dy < minimumSpacingSquared
                    }
                    if (separated) merged += candidate
                }
            merged.take(MAX_ACTIVE_POINTS)
        } catch (_: Throwable) {
            existing
        } finally {
            keypoints.release()
            descriptors.release()
        }
    }

    private fun detectPlanarFeatures(
        frame: Mat,
        boundary: List<PlanarPoint>,
        keypoints: MatOfKeyPoint,
        descriptors: Mat
    ) {
        val polygon = MatOfPoint(*boundary.map { Point(it.x, it.y) }.toTypedArray())
        try {
            if (mode == PlanarTrackingMode.OPENCV_COLMAP_SIFT) {
                val bounds = Imgproc.boundingRect(polygon)
                val left = bounds.x.coerceIn(0, frame.cols() - 1)
                val top = bounds.y.coerceIn(0, frame.rows() - 1)
                val right = (bounds.x + bounds.width).coerceIn(left + 1, frame.cols())
                val bottom = (bounds.y + bounds.height).coerceIn(top + 1, frame.rows())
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
                    Imgproc.fillPoly(mask, listOf(polygon), Scalar(255.0))
                    orb.detectAndCompute(frame, mask, keypoints, descriptors)
                } finally {
                    mask.release()
                }
            }
        } finally {
            polygon.release()
        }
    }

    private fun lostResult(frameIndex: Int, matches: Int) =
        PlanarTrackingResult(frameIndex, lastTrackedBoundary, 0, matches, 0f, false)

    private fun requireGrayFrame(frame: Mat) {
        require(!frame.empty() && frame.type() == CvType.CV_8UC1) {
            "Planar tracking requires an 8-bit grayscale frame."
        }
    }

    @Synchronized
    fun reset() {
        previousFrame?.release()
        previousFrame = null
        referenceDescriptors?.release()
        referenceDescriptors = null
        referenceKeypoints = emptyArray()
        selectedSurface = null
        activePoints = emptyList()
        frameWidth = 0
        frameHeight = 0
        lastProcessedFrameIndex = -1
        lastTrackedBoundary = emptyList()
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
        private const val MINIMUM_LK_INLIER_RATIO = 0.35
        private const val MINIMUM_DESCRIPTOR_INLIER_RATIO = 0.25
        private const val DESCRIPTOR_RATIO_THRESHOLD = 0.78f
        private const val RANSAC_MAX_ITERATIONS = 2500
        private const val RANSAC_CONFIDENCE = 0.995
        private const val MAXIMUM_SIFT_FEATURES = 1000
        private const val MINIMUM_SIFT_ROI_DIMENSION = 16
        private const val MIN_FRAME_AREA_RATIO = 0.25
        private const val MAX_FRAME_AREA_RATIO = 4.0
        private const val MIN_REFERENCE_AREA_RATIO = 0.20
        private const val MAX_REFERENCE_AREA_RATIO = 5.0
        private const val MAX_BOUNDARY_FRAME_MARGIN = 0.50
        private const val MINIMUM_EDGE_LENGTH_PX = 1.0
        private const val GEOMETRY_EPSILON = 1e-7
        private const val MAX_FRAME_CORNER_SHIFT_DIAGONAL_RATIO = 0.18
        private const val LK_WINDOW_SIZE = 21
        private const val LK_PYRAMID_LEVELS = 3
        private const val MAX_LK_PATCH_ERROR = 45f
        private const val MAX_FORWARD_BACKWARD_ERROR_PX = 1.5
        private const val DESCRIPTOR_VERIFY_INTERVAL_FRAMES = 6
        private const val FEATURE_RESEED_INTERVAL_FRAMES = 4
        private const val MIN_POINTS_BEFORE_REVERIFY = 32
        private const val MAX_ACTIVE_POINTS = 220
        private const val MIN_RESEED_SPACING_PX = 6.0
        private const val MAX_DESCRIPTOR_CORRECTION_DIAGONAL_RATIO = 0.10
        private const val STRONG_DESCRIPTOR_CONFIDENCE = 0.72f
        private const val DESCRIPTOR_CONFIDENCE_ADVANTAGE = 0.20f
    }
}
