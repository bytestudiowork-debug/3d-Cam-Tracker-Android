package com.trackstudio.app.motion.opencv

import com.trackstudio.app.motion.api.MotionTrackingEngine
import com.trackstudio.app.motion.model.MotionPoint
import com.trackstudio.app.motion.model.MotionTrackObservation
import com.trackstudio.app.motion.model.MotionTrackStatus
import com.trackstudio.app.motion.model.MotionTrackingResult
import com.trackstudio.app.tracking.AndroidSiftFeatureExtractor
import org.opencv.core.KeyPoint
import org.opencv.core.MatOfKeyPoint
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfByte
import org.opencv.core.MatOfFloat
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Size
import org.opencv.core.TermCriteria
import org.opencv.imgproc.Imgproc
import org.opencv.video.Video
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Sparse optical-flow tracker with conservative local feature reacquisition.
 * It produces image-space trajectories only and remains independent of camera solving.
 */
class OpenCvMotionTrackingEngine(
    private val windowSize: Int = DEFAULT_WINDOW_SIZE,
    private val pyramidLevels: Int = DEFAULT_PYRAMID_LEVELS,
    private val maximumPatchError: Float = DEFAULT_MAXIMUM_PATCH_ERROR
) : MotionTrackingEngine {
    private data class PointState(
        val id: String,
        var x: Float,
        var y: Float,
        var confidence: Float,
        var status: MotionTrackStatus,
        val template: Mat,
        val templateOffsetX: Float,
        val templateOffsetY: Float,
        val searchRadiusPx: Float,
        var lostFrames: Int = 0,
        var lastSiftAttemptFrame: Int = -1,
        var descriptor: ByteArray? = null,
        var featureOffsetX: Float = 0f,
        var featureOffsetY: Float = 0f
    )

    private var previousFrame: Mat? = null
    private var points: List<PointState> = emptyList()
    private var previousFrameIndex = -1
    private val featureExtractor = AndroidSiftFeatureExtractor(MAXIMUM_SIFT_FEATURES)

    init {
        require(windowSize >= 5 && windowSize % 2 == 1)
        require(pyramidLevels >= 0)
        require(maximumPatchError.isFinite() && maximumPatchError > 0f)
    }

    @Synchronized
    override fun initialize(
        firstFrame: Mat,
        selectedPoints: List<MotionPoint>,
        firstFrameIndex: Int
    ) {
        requireGrayFrame(firstFrame)
        require(firstFrameIndex >= 0)
        require(selectedPoints.map { it.id }.distinct().size == selectedPoints.size) {
            "Selected motion point identifiers must be unique."
        }
        selectedPoints.forEach { point ->
            require(point.x < firstFrame.cols() && point.y < firstFrame.rows()) {
                "Selected point ${point.id} is outside the frame."
            }
        }

        reset()
        val templateWidth = min(TEMPLATE_SIZE, firstFrame.cols())
        val templateHeight = min(TEMPLATE_SIZE, firstFrame.rows())
        require(templateWidth >= 5 && templateHeight >= 5) {
            "The tracking frame is too small to initialize feature patches."
        }
        val initialFeatures = runCatching { extractSiftFeatures(firstFrame) }.getOrNull()
        points = selectedPoints.map { point ->
            val left = (point.x.roundToInt() - templateWidth / 2).coerceIn(0, firstFrame.cols() - templateWidth)
            val top = (point.y.roundToInt() - templateHeight / 2).coerceIn(0, firstFrame.rows() - templateHeight)
            val patch = firstFrame.submat(Rect(left, top, templateWidth, templateHeight)).clone()
            val nearest = initialFeatures?.let {
                nearestFeature(it, point.x, point.y, point.searchRadiusPx)
            }
            PointState(
                id = point.id,
                x = point.x,
                y = point.y,
                confidence = 1f,
                status = MotionTrackStatus.TRACKED,
                template = patch,
                templateOffsetX = (point.x - left).coerceIn(0f, templateWidth - 1f),
                templateOffsetY = (point.y - top).coerceIn(0f, templateHeight - 1f),
                searchRadiusPx = point.searchRadiusPx,
                descriptor = nearest?.descriptor,
                featureOffsetX = nearest?.let { point.x - it.keypoint.pt.x.toFloat() } ?: 0f,
                featureOffsetY = nearest?.let { point.y - it.keypoint.pt.y.toFloat() } ?: 0f
            )
        }
        previousFrame = firstFrame.clone()
        previousFrameIndex = firstFrameIndex
    }

    @Synchronized
    override fun trackNext(frame: Mat, frameIndex: Int): MotionTrackingResult {
        requireGrayFrame(frame)
        val previous = checkNotNull(previousFrame) {
            "Initialize motion tracking before processing frames."
        }
        require(frameIndex > previousFrameIndex) {
            "Frame indices must increase for sequential tracking."
        }
        require(frame.rows() == previous.rows() && frame.cols() == previous.cols()) {
            "Motion tracking frames must keep the same dimensions."
        }

        val activePoints = points.filter { it.status == MotionTrackStatus.TRACKED }
        if (activePoints.isNotEmpty()) {
            val previousPoints = MatOfPoint2f(
                *activePoints.map { Point(it.x.toDouble(), it.y.toDouble()) }.toTypedArray()
            )
            val nextPoints = MatOfPoint2f()
            val status = MatOfByte()
            val errors = MatOfFloat()
            try {
                Video.calcOpticalFlowPyrLK(
                    previous,
                    frame,
                    previousPoints,
                    nextPoints,
                    status,
                    errors,
                    Size(windowSize.toDouble(), windowSize.toDouble()),
                    pyramidLevels,
                    TermCriteria(TermCriteria.COUNT or TermCriteria.EPS, 30, 0.01),
                    0,
                    1e-4
                )
                val locations = nextPoints.toArray()
                val valid = status.toArray()
                val patchErrors = errors.toArray()
                activePoints.forEachIndexed { index, state ->
                    val location = locations.getOrNull(index)
                    val error = patchErrors.getOrNull(index)
                    val isValid = valid.getOrNull(index)?.toInt() == 1 &&
                        location != null &&
                        error != null && error.isFinite() && error <= maximumPatchError &&
                        location.x.isFinite() && location.y.isFinite() &&
                        location.x >= 0.0 && location.y >= 0.0 &&
                        location.x < frame.cols().toDouble() && location.y < frame.rows().toDouble()

                    if (isValid) {
                        state.x = location!!.x.toFloat()
                        state.y = location.y.toFloat()
                        state.confidence = (1f - error!! / maximumPatchError).coerceIn(0f, 1f)
                        state.lostFrames = 0
                    } else {
                        state.status = MotionTrackStatus.LOST
                        state.confidence = 0f
                        state.lostFrames = 1
                    }
                }
            } finally {
                previousPoints.release()
                nextPoints.release()
                status.release()
                errors.release()
            }
        }

        // SIFT is a recovery path, not a per-frame tracker. Run it only for lost
        // points that have a descriptor, and throttle retries while they remain lost.
        val siftRecoveryPoints = points.filter { state ->
            state.status == MotionTrackStatus.LOST &&
                state.descriptor != null &&
                (state.lastSiftAttemptFrame < 0 ||
                    frameIndex - state.lastSiftAttemptFrame >= SIFT_RETRY_INTERVAL_FRAMES)
        }
        if (siftRecoveryPoints.isNotEmpty()) {
            siftRecoveryPoints.forEach { it.lastSiftAttemptFrame = frameIndex }
            val currentFeatures = runCatching { extractSiftFeatures(frame) }.getOrNull()
            if (currentFeatures != null) {
                siftRecoveryPoints.forEach { state ->
                    if (matchSiftFeature(state, currentFeatures)) {
                        state.status = MotionTrackStatus.TRACKED
                    }
                }
            }
        }

        // Keep attempting conservative template reacquisition while a point is occluded.
        points.filter { it.status == MotionTrackStatus.LOST }.forEach { state ->
            if (tryReacquire(state, frame)) {
                state.status = MotionTrackStatus.TRACKED
            } else {
                state.lostFrames += 1
                state.confidence = 0f
            }
        }

        previous.release()
        previousFrame = frame.clone()
        previousFrameIndex = frameIndex

        return MotionTrackingResult(
            frameIndex = frameIndex,
            observations = points.map { state ->
                MotionTrackObservation(
                    pointId = state.id,
                    frameIndex = frameIndex,
                    x = state.x,
                    y = state.y,
                    confidence = state.confidence,
                    status = state.status
                )
            }
        )
    }

    private data class SiftFrameFeatures(
        val keypoints: Array<KeyPoint>,
        val descriptors: Array<ByteArray>
    )

    private data class FeatureCandidate(
        val keypoint: KeyPoint,
        val descriptor: ByteArray
    )

    private fun extractSiftFeatures(frame: Mat): SiftFrameFeatures {
        val keypoints = MatOfKeyPoint()
        val descriptors = Mat()
        val mask = Mat()
        try {
            featureExtractor.detectAndCompute(frame, mask, keypoints, descriptors)
            val detected = keypoints.toArray()
            val rows = Array(descriptors.rows()) { row ->
                ByteArray(DESCRIPTOR_LENGTH).also { data ->
                    check(descriptors.get(row, 0, data) == DESCRIPTOR_LENGTH)
                }
            }
            return SiftFrameFeatures(detected, rows)
        } finally {
            keypoints.release()
            descriptors.release()
            mask.release()
        }
    }

    private fun nearestFeature(
        features: SiftFrameFeatures,
        x: Float,
        y: Float,
        radius: Float
    ): FeatureCandidate? {
        var best: FeatureCandidate? = null
        var bestDistance = radius * radius
        features.keypoints.forEachIndexed { index, keypoint ->
            val dx = keypoint.pt.x.toFloat() - x
            val dy = keypoint.pt.y.toFloat() - y
            val distance = dx * dx + dy * dy
            if (distance <= bestDistance) {
                bestDistance = distance
                best = FeatureCandidate(keypoint, features.descriptors[index])
            }
        }
        return best
    }

    private fun matchSiftFeature(state: PointState, features: SiftFrameFeatures): Boolean {
        val anchor = state.descriptor ?: return false
        val radius = (state.searchRadiusPx + state.lostFrames * REACQUIRE_RADIUS_STEP)
            .coerceAtMost(MAX_REACQUIRE_RADIUS.toFloat())
        val candidates = ArrayList<FeatureCandidate>()
        features.keypoints.forEachIndexed { index, keypoint ->
            val dx = keypoint.pt.x.toFloat() - state.x
            val dy = keypoint.pt.y.toFloat() - state.y
            if (dx * dx + dy * dy <= radius * radius) {
                candidates += FeatureCandidate(keypoint, features.descriptors[index])
            }
        }
        if (candidates.size < 2) return false
        val candidateDescriptors = ByteArray(candidates.size * DESCRIPTOR_LENGTH)
        candidates.forEachIndexed { index, candidate ->
            System.arraycopy(candidate.descriptor, 0, candidateDescriptors,
                index * DESCRIPTOR_LENGTH, DESCRIPTOR_LENGTH)
        }
        val matchedIndex = ColmapSiftMatcher.match(
            anchor, candidateDescriptors, candidates.size
        ) ?: return false
        val matched = candidates.getOrNull(matchedIndex) ?: return false
        state.x = matched.keypoint.pt.x.toFloat() + state.featureOffsetX
        state.y = matched.keypoint.pt.y.toFloat() + state.featureOffsetY
        state.descriptor = matched.descriptor.copyOf()
        state.confidence = 0.9f
        state.lostFrames = 0
        return true
    }

    private fun tryReacquire(state: PointState, frame: Mat): Boolean {
        if (state.template.empty() || state.template.cols() > frame.cols() || state.template.rows() > frame.rows()) {
            return false
        }
        val radius = (state.searchRadiusPx.roundToInt() + state.lostFrames * REACQUIRE_RADIUS_STEP)
            .coerceAtMost(MAX_REACQUIRE_RADIUS)
        val maxLeft = frame.cols() - state.template.cols()
        val maxTop = frame.rows() - state.template.rows()
        val left = (state.x.roundToInt() - radius - state.templateOffsetX.roundToInt()).coerceIn(0, maxLeft)
        val top = (state.y.roundToInt() - radius - state.templateOffsetY.roundToInt()).coerceIn(0, maxTop)
        val width = min(maxLeft - left + state.template.cols(), radius * 2 + state.template.cols())
        val height = min(maxTop - top + state.template.rows(), radius * 2 + state.template.rows())
        if (width < state.template.cols() || height < state.template.rows()) return false

        val searchRegion = frame.submat(Rect(left, top, width, height))
        val scores = Mat()
        try {
            Imgproc.matchTemplate(searchRegion, state.template, scores, Imgproc.TM_CCOEFF_NORMED)
            val best = Core.minMaxLoc(scores)
            if (!best.maxVal.isFinite() || best.maxVal < MIN_REACQUIRE_SCORE) return false
            state.x = (left + best.maxLoc.x + state.templateOffsetX).toFloat()
            state.y = (top + best.maxLoc.y + state.templateOffsetY).toFloat()
            state.confidence = best.maxVal.toFloat().coerceIn(0f, 1f)
            state.lostFrames = 0
            return true
        } finally {
            searchRegion.release()
            scores.release()
        }
    }

    @Synchronized
    override fun reset() {
        previousFrame?.release()
        previousFrame = null
        points.forEach { it.template.release() }
        points = emptyList()
        previousFrameIndex = -1
    }

    private fun requireGrayFrame(frame: Mat) {
        require(!frame.empty() && frame.type() == CvType.CV_8UC1) {
            "Motion tracking requires a non-empty 8-bit grayscale frame."
        }
    }

    private companion object {
        const val DEFAULT_WINDOW_SIZE = 21
        const val DEFAULT_PYRAMID_LEVELS = 3
        const val DEFAULT_MAXIMUM_PATCH_ERROR = 45f
        const val TEMPLATE_SIZE = 15
        const val REACQUIRE_RADIUS_STEP = 12
        const val MAX_REACQUIRE_RADIUS = 240
        const val MIN_REACQUIRE_SCORE = 0.82
        const val MAXIMUM_SIFT_FEATURES = 1800
        const val SIFT_RETRY_INTERVAL_FRAMES = 3
        const val DESCRIPTOR_LENGTH = 128
    }
}
