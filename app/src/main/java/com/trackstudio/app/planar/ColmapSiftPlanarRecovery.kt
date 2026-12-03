package com.trackstudio.app.planar

import com.trackstudio.app.tracking.AndroidSiftFeatureExtractor
import org.opencv.calib3d.Calib3d
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfKeyPoint
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.imgproc.Imgproc

/** A validated recovery estimate from the immutable first-frame feature bank. */
internal data class PlanarSiftRecoveryResult(
    val surface: SurfaceRegion,
    val trackedPoints: List<Point>,
    val confidence: Float,
    val correspondenceCount: Int
)

/**
 * COLMAP-backed long-range recovery for a planar surface.
 *
 * The reference descriptors and their original image coordinates remain fixed for the
 * lifetime of a selection. Each recovery estimates one homography from that reference
 * directly to the current frame, avoiding accumulated frame-to-frame drift.
 */
internal class ColmapSiftPlanarRecovery(
    private val maximumReferenceFeatures: Int = 512,
    private val maximumFrameFeatures: Int = 1600,
    private val minimumInliers: Int = 6
) : AutoCloseable {
    private val extractor = AndroidSiftFeatureExtractor(maximumFrameFeatures)
    private var referencePoints: List<Point> = emptyList()
    private var referenceDescriptors: ByteArray = ByteArray(0)
    private var referenceSurface: SurfaceRegion? = null
    private var frameWidth = 0
    private var frameHeight = 0

    init {
        require(maximumReferenceFeatures in 6..512)
        require(maximumFrameFeatures in 32..2048)
        require(minimumInliers >= 4)
    }

    @Synchronized
    fun initialize(frame: Mat, surface: SurfaceRegion) {
        requireGrayFrame(frame)
        require(surface.vertices.all {
            it.x >= 0.0 && it.y >= 0.0 && it.x < frame.cols() && it.y < frame.rows()
        }) { "The reference surface must lie inside the frame." }

        reset()
        val mask = Mat.zeros(frame.rows(), frame.cols(), CvType.CV_8UC1)
        val polygon = MatOfPoint(*surface.vertices.map { Point(it.x, it.y) }.toTypedArray())
        val keypoints = MatOfKeyPoint()
        val descriptors = Mat()
        try {
            Imgproc.fillPoly(mask, listOf(polygon), Scalar(255.0))
            // Extract a larger frame-wide candidate set, then apply the polygon mask.
            // Limiting native SIFT to 512 before masking can discard most features when
            // the selected surface occupies only a small part of the frame.
            extractor.detectAndCompute(frame, mask, keypoints, descriptors)
            val allPoints = keypoints.toArray().map { Point(it.pt.x, it.pt.y) }
            require(descriptors.rows() == allPoints.size) {
                "The reference SIFT keypoints and descriptors do not match."
            }
            val referenceCount = minOf(allPoints.size, maximumReferenceFeatures)
            require(referenceCount >= minimumInliers) {
                "COLMAP recovery needs at least $minimumInliers SIFT features inside the selected surface."
            }
            val points = allPoints.take(referenceCount)
            val selectedDescriptors = descriptors.rowRange(0, referenceCount)
            val packed = try {
                ByteArray(referenceCount * DESCRIPTOR_LENGTH).also { output ->
                    require(selectedDescriptors.get(0, 0, output) == output.size) {
                        "Could not read the reference SIFT descriptors."
                    }
                }
            } finally {
                selectedDescriptors.release()
            }
            referencePoints = points
            referenceDescriptors = packed
            referenceSurface = SurfaceRegion(surface.vertices.toList())
            frameWidth = frame.cols()
            frameHeight = frame.rows()
        } finally {
            mask.release()
            polygon.release()
            keypoints.release()
            descriptors.release()
        }
    }

    @Synchronized
    fun recover(frame: Mat): PlanarSiftRecoveryResult? {
        requireGrayFrame(frame)
        val sourceSurface = referenceSurface ?: return null
        if (frame.cols() != frameWidth || frame.rows() != frameHeight) return null

        val keypoints = MatOfKeyPoint()
        val descriptors = Mat()
        val emptyMask = Mat()
        val source = MatOfPoint2f()
        val target = MatOfPoint2f()
        val inlierMask = Mat()
        var homography: Mat? = null
        try {
            // Full-frame extraction is intentional for recovery after a large jump or
            // temporary occlusion. It runs only on the COLMAP recovery path, not each LK frame.
            extractor.detectAndCompute(frame, emptyMask, keypoints, descriptors)
            val candidatePoints = keypoints.toArray().map { Point(it.pt.x, it.pt.y) }
            if (candidatePoints.size < minimumInliers || descriptors.rows() != candidatePoints.size) return null
            val candidateBytes = ByteArray(descriptors.rows() * DESCRIPTOR_LENGTH)
            if (descriptors.get(0, 0, candidateBytes) != candidateBytes.size) return null

            val matches = ColmapSiftBatchMatcher.matchMany(
                referenceDescriptors, referencePoints.size, candidateBytes, candidatePoints.size
            )
            if (matches.size < minimumInliers) return null

            source.fromArray(*matches.map { referencePoints[it.first] }.toTypedArray())
            target.fromArray(*matches.map { candidatePoints[it.second] }.toTypedArray())
            homography = Calib3d.findHomography(
                source, target, Calib3d.RANSAC, RANSAC_THRESHOLD_PX,
                inlierMask, RANSAC_MAX_ITERATIONS, RANSAC_CONFIDENCE
            )
            if (homography == null || homography.empty()) return null

            val maskBytes = ByteArray(inlierMask.total().toInt())
            if (maskBytes.isEmpty() || inlierMask.get(0, 0, maskBytes) != maskBytes.size) return null
            val inlierIndices = maskBytes.indices.filter { (maskBytes[it].toInt() and 0xff) != 0 }
            val required = maxOf(minimumInliers, (matches.size * MINIMUM_INLIER_RATIO).toInt())
            if (inlierIndices.size < required) return null

            val inlierPoints = inlierIndices.map { candidatePoints[matches[it].second] }
            if (!hasSpatialCoverage(inlierPoints)) return null
            val inputPolygon = MatOfPoint2f(
                *sourceSurface.vertices.map { Point(it.x, it.y) }.toTypedArray()
            )
            val outputPolygon = MatOfPoint2f()
            try {
                org.opencv.core.Core.perspectiveTransform(inputPolygon, outputPolygon, homography)
                val projected = outputPolygon.toArray().map { SurfaceFeaturePoint(it.x, it.y) }
                if (projected.size != sourceSurface.vertices.size ||
                    projected.any { !it.x.isFinite() || !it.y.isFinite() }
                ) return null
                val resultSurface = runCatching { SurfaceRegion(projected) }.getOrNull() ?: return null
                val oldArea = SurfaceRegion.area(sourceSurface.vertices)
                val newArea = SurfaceRegion.area(resultSurface.vertices)
                val areaRatio = newArea / oldArea
                if (!areaRatio.isFinite() || areaRatio !in MINIMUM_AREA_RATIO..MAXIMUM_AREA_RATIO) return null
                if (projected.any {
                    it.x < -frameWidth * FRAME_MARGIN || it.x > frameWidth * (1.0 + FRAME_MARGIN) ||
                        it.y < -frameHeight * FRAME_MARGIN || it.y > frameHeight * (1.0 + FRAME_MARGIN)
                }) return null

                return PlanarSiftRecoveryResult(
                    surface = resultSurface,
                    trackedPoints = inlierPoints,
                    confidence = (inlierIndices.size.toFloat() / matches.size).coerceIn(0f, 1f),
                    correspondenceCount = matches.size
                )
            } finally {
                inputPolygon.release()
                outputPolygon.release()
            }
        } finally {
            keypoints.release()
            descriptors.release()
            emptyMask.release()
            source.release()
            target.release()
            inlierMask.release()
            homography?.release()
        }
    }

    private fun hasSpatialCoverage(points: List<Point>): Boolean {
        if (points.size < minimumInliers) return false
        val minX = points.minOf { it.x }
        val maxX = points.maxOf { it.x }
        val minY = points.minOf { it.y }
        val maxY = points.maxOf { it.y }
        val coverage = ((maxX - minX) * (maxY - minY)) /
            (frameWidth.toDouble() * frameHeight.toDouble())
        return coverage.isFinite() && coverage >= MINIMUM_SPATIAL_COVERAGE
    }

    @Synchronized
    fun reset() {
        referencePoints = emptyList()
        referenceDescriptors = ByteArray(0)
        referenceSurface = null
        frameWidth = 0
        frameHeight = 0
    }

    override fun close() = reset()

    private fun requireGrayFrame(frame: Mat) {
        require(!frame.empty() && frame.type() == CvType.CV_8UC1) {
            "COLMAP planar recovery requires a non-empty 8-bit grayscale frame."
        }
    }

    private companion object {
        const val DESCRIPTOR_LENGTH = 128
        const val RANSAC_THRESHOLD_PX = 3.0
        const val RANSAC_MAX_ITERATIONS = 3000
        const val RANSAC_CONFIDENCE = 0.995
        const val MINIMUM_INLIER_RATIO = 0.35
        const val MINIMUM_SPATIAL_COVERAGE = 0.0015
        const val MINIMUM_AREA_RATIO = 0.12
        const val MAXIMUM_AREA_RATIO = 8.0
        const val FRAME_MARGIN = 0.25
    }
}
