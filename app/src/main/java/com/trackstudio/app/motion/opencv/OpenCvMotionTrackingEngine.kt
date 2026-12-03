package com.trackstudio.app.motion.opencv

import com.trackstudio.app.motion.api.MotionTrackingEngine
import com.trackstudio.app.motion.model.MotionPoint
import com.trackstudio.app.motion.model.MotionSearchMode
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
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.core.TermCriteria
import org.opencv.imgproc.Imgproc
import org.opencv.video.Video
import java.util.IdentityHashMap
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Sparse optical-flow tracker with conservative local feature reacquisition.
 * It produces image-space trajectories only and remains independent of camera solving.
 */
class OpenCvMotionTrackingEngine(
    private val windowSize: Int = DEFAULT_WINDOW_SIZE,
    private val pyramidLevels: Int = DEFAULT_PYRAMID_LEVELS,
    private val maximumPatchError: Float = DEFAULT_MAXIMUM_PATCH_ERROR,
    private val useColmapRecovery: Boolean = true
) : MotionTrackingEngine {
    private data class PointState(
        val id: String,
        var x: Float,
        var y: Float,
        var confidence: Float,
        var status: MotionTrackStatus,
        val template: Mat,
        val referenceTemplate: Mat,
        val templateOffsetX: Float,
        val templateOffsetY: Float,
        val searchRadiusPx: Float,
        val searchMode: MotionSearchMode,
        var supportFeatures: List<Point> = emptyList(),
        var lostFrames: Int = 0,
        var lastSiftAttemptFrame: Int = -1,
        var descriptor: ByteArray? = null,
        var featureOffsetX: Float = 0f,
        var featureOffsetY: Float = 0f,
        var lastTemplateUpdateFrame: Int = -1,
        var velocityX: Float = 0f,
        var velocityY: Float = 0f,
        var circleAnchors: List<CircleFeatureAnchor> = emptyList(),
        var circleAnchorCenterX: Float = 0f,
        var circleAnchorCenterY: Float = 0f
    )

    private var previousFrame: Mat? = null
    private var points: List<PointState> = emptyList()
    private var previousFrameIndex = -1
    private val featureExtractor = AndroidSiftFeatureExtractor(MAXIMUM_SIFT_FEATURES)
    // Share one SIFT extraction across every selected point in the same frame.
    // Keep only the adjacent pair needed by normal tracking and LOST recovery.
    private val siftFeatureCache = IdentityHashMap<Mat, MutableMap<String, SiftFrameFeatures>>()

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
        points = selectedPoints.map { point ->
            val left = (point.x.roundToInt() - templateWidth / 2).coerceIn(0, firstFrame.cols() - templateWidth)
            val top = (point.y.roundToInt() - templateHeight / 2).coerceIn(0, firstFrame.rows() - templateHeight)
            val patch = firstFrame.submat(Rect(left, top, templateWidth, templateHeight)).clone()
            PointState(
                id = point.id,
                x = point.x,
                y = point.y,
                confidence = 1f,
                status = MotionTrackStatus.TRACKED,
                template = patch,
                referenceTemplate = patch.clone(),
                templateOffsetX = (point.x - left).coerceIn(0f, templateWidth - 1f),
                templateOffsetY = (point.y - top).coerceIn(0f, templateHeight - 1f),
                searchRadiusPx = point.searchRadiusPx,
                searchMode = point.searchMode,
                supportFeatures = if (point.searchMode == MotionSearchMode.CIRCLE) {
                    extractCircleFeatures(firstFrame, point.x, point.y, point.searchRadiusPx)
                } else emptyList()
            )
        }
        if (useColmapRecovery) {
            points.forEach { state ->
                val seedFeatures = runCatching {
                    extractSiftFeatures(firstFrame, state.x, state.y, state.searchRadiusPx)
                }.getOrNull()
                val seed = seedFeatures?.let { nearestFeature(it, state.x, state.y, state.searchRadiusPx) }
                if (seed != null) {
                    state.descriptor = seed.descriptor.copyOf()
                    state.featureOffsetX = state.x - seed.x
                    state.featureOffsetY = state.y - seed.y
                }
                if (state.searchMode == MotionSearchMode.CIRCLE && seedFeatures != null) {
                    state.circleAnchors = seedFeatures.keypoints.mapIndexedNotNull { index, keypoint ->
                        val featureX = keypoint.pt.x.toFloat() + seedFeatures.originX
                        val featureY = keypoint.pt.y.toFloat() + seedFeatures.originY
                        val dx = featureX - state.x
                        val dy = featureY - state.y
                        if (dx * dx + dy * dy <= state.searchRadiusPx * state.searchRadiusPx) {
                            CircleFeatureAnchor(featureX, featureY, seedFeatures.descriptors[index].copyOf())
                        } else null
                    }.take(MAX_CIRCLE_FEATURES)
                    state.circleAnchorCenterX = state.x
                    state.circleAnchorCenterY = state.y
                }
            }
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
        val cacheIterator = siftFeatureCache.keys.iterator()
        while (cacheIterator.hasNext()) {
            val cachedFrame = cacheIterator.next()
            if (cachedFrame !== previous && cachedFrame !== frame) cacheIterator.remove()
        }

        // POINT mode preserves the original single-target LK pipeline. CIRCLE mode
        // follows a cloud of local features and estimates the centre from their
        // robust consensus displacement.
        val activePoints = points.filter {
            it.status == MotionTrackStatus.TRACKED && it.searchMode == MotionSearchMode.POINT
        }
        if (activePoints.isNotEmpty()) {
            val previousPoints = MatOfPoint2f(
                *activePoints.map { Point(it.x.toDouble(), it.y.toDouble()) }.toTypedArray()
            )
            val nextPoints = MatOfPoint2f()
            val status = MatOfByte()
            val errors = MatOfFloat()
            val backwardInput = MatOfPoint2f()
            val backwardOutput = MatOfPoint2f()
            val backwardStatus = MatOfByte()
            val backwardErrors = MatOfFloat()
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
                // OpenCV may leave output Mats unallocated when LK cannot produce
                // estimates (notably on abrupt target disappearance). Treat those
                // outputs as empty instead of calling MatOfByte.toArray() on an
                // uninitialized native Mat.
                val locations = if (!nextPoints.empty()) nextPoints.toArray() else emptyArray()
                val valid = if (!status.empty()) status.toArray() else ByteArray(0)
                val patchErrors = if (!errors.empty()) errors.toArray() else FloatArray(0)
                val previousLocations = previousPoints.toArray()
                val candidateIndices = ArrayList<Int>(activePoints.size)
                val candidateLocations = ArrayList<Point>(activePoints.size)
                activePoints.forEachIndexed { index, _ ->
                    val location = locations.getOrNull(index)
                    val error = patchErrors.getOrNull(index)
                    val forwardValid = valid.getOrNull(index)?.toInt() == 1 &&
                        location != null && error != null && error.isFinite() &&
                        error <= maximumPatchError &&
                        location.x.isFinite() && location.y.isFinite() &&
                        location.x >= 0.0 && location.y >= 0.0 &&
                        location.x < frame.cols().toDouble() &&
                        location.y < frame.rows().toDouble()
                    if (forwardValid) {
                        candidateIndices += index
                        candidateLocations += location!!
                    }
                }

                // A forward LK estimate is accepted only if tracking it back to the
                // previous frame returns close to the original selected position.
                if (candidateLocations.isNotEmpty()) {
                    backwardInput.fromArray(*candidateLocations.toTypedArray())
                    Video.calcOpticalFlowPyrLK(
                        frame,
                        previous,
                        backwardInput,
                        backwardOutput,
                        backwardStatus,
                        backwardErrors,
                        Size(windowSize.toDouble(), windowSize.toDouble()),
                        pyramidLevels,
                        TermCriteria(TermCriteria.COUNT or TermCriteria.EPS, 30, 0.01),
                        0,
                        1e-4
                    )
                }
                val returnedLocations = if (!backwardOutput.empty()) backwardOutput.toArray() else emptyArray()
                val returnedStatus = if (!backwardStatus.empty()) backwardStatus.toArray() else ByteArray(0)
                val backwardByOriginalIndex = HashMap<Int, Point>()
                candidateIndices.forEachIndexed { candidateIndex, originalIndex ->
                    val returned = returnedLocations.getOrNull(candidateIndex)
                    if (returnedStatus.getOrNull(candidateIndex)?.toInt() == 1 &&
                        returned != null && returned.x.isFinite() && returned.y.isFinite()
                    ) {
                        backwardByOriginalIndex[originalIndex] = returned
                    }
                }

                activePoints.forEachIndexed { index, state ->
                    val location = locations.getOrNull(index)
                    val error = patchErrors.getOrNull(index)
                    val original = previousLocations.getOrNull(index)
                    val returned = backwardByOriginalIndex[index]
                    val roundTripError = if (returned != null && original != null) {
                        kotlin.math.hypot(returned.x - original.x, returned.y - original.y)
                    } else Double.POSITIVE_INFINITY
                    val isValid = location != null && error != null &&
                        error.isFinite() && error <= maximumPatchError &&
                        roundTripError.isFinite() &&
                        roundTripError <= MAX_FORWARD_BACKWARD_ERROR_PX &&
                        isMotionPlausible(state, location) &&
                        isAppearanceConsistent(state, frame, location)
                    if (isValid) {
                        val deltaX = location!!.x.toFloat() - state.x
                        val deltaY = location.y.toFloat() - state.y
                        state.velocityX = state.velocityX * VELOCITY_SMOOTHING + deltaX * (1f - VELOCITY_SMOOTHING)
                        state.velocityY = state.velocityY * VELOCITY_SMOOTHING + deltaY * (1f - VELOCITY_SMOOTHING)
                        state.x = location.x.toFloat()
                        state.y = location.y.toFloat()
                        val photometricConfidence =
                            (1f - error!! / maximumPatchError).coerceIn(0f, 1f)
                        val geometricConfidence = (1f -
                            (roundTripError / MAX_FORWARD_BACKWARD_ERROR_PX).toFloat())
                            .coerceIn(0f, 1f)
                        state.confidence = min(photometricConfidence, geometricConfidence)
                        state.lostFrames = 0
                        // Slowly adapt the fallback patch only after a clean, repeatable
                        // LK estimate. This handles gradual lighting/appearance changes
                        // without letting a single weak frame rewrite the reference.
                        if (state.confidence >= TEMPLATE_REFRESH_MIN_CONFIDENCE &&
                            frameIndex - state.lastTemplateUpdateFrame >= TEMPLATE_REFRESH_INTERVAL_FRAMES
                        ) {
                            refreshTemplate(state, frame, frameIndex)
                        }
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
                backwardInput.release()
                backwardOutput.release()
                backwardStatus.release()
                backwardErrors.release()
            }
        }

        trackCircleRegions(previous, frame, frameIndex)

        // COLMAP mode periodically verifies healthy POINT-mode LK tracks with their SIFT
        // descriptor. Weak optical-flow estimates get an earlier check; strong tracks
        // are checked every few frames. This can correct gradual LK drift locally.
        if (useColmapRecovery) {
            val siftAssistedPoints = points.filter { state ->
                state.searchMode == MotionSearchMode.POINT &&
                    state.status == MotionTrackStatus.TRACKED &&
                    (state.confidence < SIFT_ASSIST_CONFIDENCE || frameIndex % SIFT_VERIFY_INTERVAL_FRAMES == 0) &&
                    (state.lastSiftAttemptFrame < 0 || frameIndex - state.lastSiftAttemptFrame >= SIFT_MIN_RETRY_INTERVAL_FRAMES)
            }
            siftAssistedPoints.forEach { state ->
                state.lastSiftAttemptFrame = frameIndex
                val assistedFeatures = runCatching {
                    extractSiftFeatures(frame, state.x, state.y, state.searchRadiusPx)
                }.getOrNull()
                if (assistedFeatures != null) matchSiftFeature(state, assistedFeatures, frame)
            }

            // LOST points get a wider local descriptor recovery search.
            val siftRecoveryPoints = points.filter { state ->
                state.searchMode == MotionSearchMode.POINT &&
                    state.status == MotionTrackStatus.LOST &&
                    (state.lastSiftAttemptFrame < 0 ||
                        frameIndex - state.lastSiftAttemptFrame >= SIFT_RETRY_INTERVAL_FRAMES)
            }
            siftRecoveryPoints.forEach { state ->
                state.lastSiftAttemptFrame = frameIndex
                val radius = (state.searchRadiusPx + state.lostFrames * REACQUIRE_RADIUS_STEP)
                    .coerceAtMost(MAX_REACQUIRE_RADIUS.toFloat())
                if (state.descriptor == null) {
                    val previousFeatures = runCatching {
                        extractSiftFeatures(previous, state.x, state.y, radius)
                    }.getOrNull()
                    val seed = previousFeatures?.let {
                        nearestFeature(it, state.x, state.y, state.searchRadiusPx)
                    }
                    if (seed != null) {
                        state.descriptor = seed.descriptor.copyOf()
                        state.featureOffsetX = state.x - seed.x
                        state.featureOffsetY = state.y - seed.y
                    }
                }
                if (state.descriptor != null) {
                    val currentFeatures = runCatching {
                        extractSiftFeatures(frame, state.x, state.y, radius)
                    }.getOrNull()
                    if (currentFeatures != null && matchSiftFeature(state, currentFeatures, frame)) {
                        state.status = MotionTrackStatus.TRACKED
                    }
                }
            }
        }

        // Keep attempting conservative template reacquisition while a point is occluded.
        points.filter { it.status == MotionTrackStatus.LOST && it.searchMode == MotionSearchMode.POINT }.forEach { state ->
            if (tryReacquire(state, frame)) {
                state.status = MotionTrackStatus.TRACKED
                // Template matching can bridge a short occlusion, but its patch may
                // have drifted. Force COLMAP to seed a fresh descriptor from this
                // newly recovered location if the point is lost again.
                if (useColmapRecovery) state.descriptor = null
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

    /**
     * Tracks all detected features inside each circular selection region. A median
     * displacement rejects individual mismatches and moves the selected centre with
     * the local object's dominant motion rather than following one centre pixel.
     */
    private fun trackCircleRegions(previous: Mat, frame: Mat, frameIndex: Int) {
        points.filter { it.searchMode == MotionSearchMode.CIRCLE }.forEach { state ->
            if (useColmapRecovery &&
                (state.status == MotionTrackStatus.LOST || frameIndex % SIFT_VERIFY_INTERVAL_FRAMES == 0) &&
                trackCircleWithSift(state, frame)
            ) return@forEach

            if (state.status == MotionTrackStatus.LOST) {
                // Reacquire the centre conservatively with its immutable seed patch,
                // then rebuild the surrounding feature cloud at that recovered centre.
                // Never declare a circle recovered merely because background corners
                // happen to exist near its old location.
                if (tryReacquire(state, frame)) {
                    val recovered = extractCircleFeatures(frame, state.x, state.y, state.searchRadiusPx)
                    if (recovered.size >= MIN_CIRCLE_FEATURES) {
                        state.supportFeatures = recovered
                        state.status = MotionTrackStatus.TRACKED
                        state.confidence = 0.35f
                        state.lostFrames = 0
                    } else {
                        state.confidence = 0f
                        state.lostFrames += 1
                    }
                } else {
                    state.lostFrames += 1
                }
                return@forEach
            }

            var source = state.supportFeatures
            if (source.size < MIN_CIRCLE_FEATURES) {
                source = extractCircleFeatures(previous, state.x, state.y, state.searchRadiusPx)
                state.supportFeatures = source
                if (source.size < MIN_CIRCLE_FEATURES) {
                    state.status = MotionTrackStatus.LOST
                    state.confidence = 0f
                    state.lostFrames += 1
                    return@forEach
                }
            }

            val input = MatOfPoint2f(*state.supportFeatures.toTypedArray())
            val output = MatOfPoint2f()
            val forwardStatus = MatOfByte()
            val forwardErrors = MatOfFloat()
            val backwardInput = MatOfPoint2f()
            val backwardOutput = MatOfPoint2f()
            val backwardStatus = MatOfByte()
            val backwardErrors = MatOfFloat()
            try {
                Video.calcOpticalFlowPyrLK(
                    previous, frame, input, output, forwardStatus, forwardErrors,
                    Size(windowSize.toDouble(), windowSize.toDouble()), pyramidLevels,
                    TermCriteria(TermCriteria.COUNT or TermCriteria.EPS, 30, 0.01), 0, 1e-4
                )
                val next = if (!output.empty()) output.toArray() else emptyArray()
                val statuses = if (!forwardStatus.empty()) forwardStatus.toArray() else ByteArray(0)
                val errors = if (!forwardErrors.empty()) forwardErrors.toArray() else FloatArray(0)
                val candidates = ArrayList<Pair<Point, Point>>()
                state.supportFeatures.forEachIndexed { index, old ->
                    val new = next.getOrNull(index)
                    val error = errors.getOrNull(index)
                    if (statuses.getOrNull(index)?.toInt() == 1 && new != null &&
                        error != null && error.isFinite() && error <= maximumPatchError &&
                        new.x >= 0.0 && new.y >= 0.0 &&
                        new.x < frame.cols().toDouble() && new.y < frame.rows().toDouble()
                    ) candidates += old to new
                }
                if (candidates.isNotEmpty()) {
                    backwardInput.fromArray(*candidates.map { it.second }.toTypedArray())
                    Video.calcOpticalFlowPyrLK(
                        frame, previous, backwardInput, backwardOutput, backwardStatus, backwardErrors,
                        Size(windowSize.toDouble(), windowSize.toDouble()), pyramidLevels,
                        TermCriteria(TermCriteria.COUNT or TermCriteria.EPS, 30, 0.01), 0, 1e-4
                    )
                }
                val returned = if (!backwardOutput.empty()) backwardOutput.toArray() else emptyArray()
                val backStatus = if (!backwardStatus.empty()) backwardStatus.toArray() else ByteArray(0)
                val dx = ArrayList<Float>()
                val dy = ArrayList<Float>()
                val accepted = ArrayList<Point>()
                candidates.forEachIndexed { index, pair ->
                    val back = returned.getOrNull(index)
                    if (backStatus.getOrNull(index)?.toInt() == 1 && back != null &&
                        kotlin.math.hypot(back.x - pair.first.x, back.y - pair.first.y) <= MAX_FORWARD_BACKWARD_ERROR_PX
                    ) {
                        dx += (pair.second.x - pair.first.x).toFloat()
                        dy += (pair.second.y - pair.first.y).toFloat()
                        accepted += pair.second
                    }
                }
                val minimumAccepted = maxOf(MIN_CIRCLE_FEATURES, (state.supportFeatures.size * CIRCLE_MIN_INLIER_RATIO).toInt())
                if (accepted.size >= minimumAccepted) {
                    val moveX = median(dx)
                    val moveY = median(dy)
                    val nextX = state.x + moveX
                    val nextY = state.y + moveY
                    if (nextX >= 0f && nextY >= 0f && nextX < frame.cols() && nextY < frame.rows()) {
                        state.x = nextX
                        state.y = nextY
                        state.velocityX = state.velocityX * VELOCITY_SMOOTHING + moveX * (1f - VELOCITY_SMOOTHING)
                        state.velocityY = state.velocityY * VELOCITY_SMOOTHING + moveY * (1f - VELOCITY_SMOOTHING)
                        val newlyDetected = extractCircleFeatures(frame, state.x, state.y, state.searchRadiusPx)
                        state.supportFeatures = mergeCircleFeatures(accepted, newlyDetected)
                        state.confidence = (accepted.size.toFloat() / source.size.coerceAtLeast(1)).coerceIn(0f, 1f)
                        state.status = MotionTrackStatus.TRACKED
                        state.lostFrames = 0
                    } else {
                        state.status = MotionTrackStatus.LOST
                        state.confidence = 0f
                        state.lostFrames += 1
                    }
                } else {
                    state.status = MotionTrackStatus.LOST
                    state.confidence = 0f
                    state.lostFrames += 1
                }
            } finally {
                input.release()
                output.release()
                forwardStatus.release()
                forwardErrors.release()
                backwardInput.release()
                backwardOutput.release()
                backwardStatus.release()
                backwardErrors.release()
            }
        }
    }

    private data class CircleFeatureAnchor(
        val x: Float,
        val y: Float,
        val descriptor: ByteArray
    )

    /**
     * Descriptor-assisted consensus for Circle Search. Each stored SIFT feature is
     * matched independently inside the current circle ROI; a median displacement
     * from at least three unique matches updates the circle centre. LK remains the
     * normal frame-to-frame path between these periodic SIFT checks.
     */
    private fun trackCircleWithSift(state: PointState, frame: Mat): Boolean {
        val anchors = state.circleAnchors
        if (anchors.size < MIN_CIRCLE_SIFT_MATCHES) return false
        val searchRadius = (state.searchRadiusPx + state.lostFrames * REACQUIRE_RADIUS_STEP)
            .coerceAtMost(MAX_REACQUIRE_RADIUS.toFloat())
        val features = runCatching {
            extractSiftFeatures(frame, state.x, state.y, searchRadius)
        }.getOrNull() ?: return false
        if (features.keypoints.size < 2) return false

        val candidates = features.keypoints.mapIndexedNotNull { index, keypoint ->
            val x = keypoint.pt.x.toFloat() + features.originX
            val y = keypoint.pt.y.toFloat() + features.originY
            val dx = x - state.x
            val dy = y - state.y
            if (dx * dx + dy * dy <= searchRadius * searchRadius) {
                FeatureCandidate(x, y, features.descriptors[index])
            } else null
        }
        if (candidates.size < 2) return false
        val packed = ByteArray(candidates.size * DESCRIPTOR_LENGTH)
        candidates.forEachIndexed { index, candidate ->
            System.arraycopy(candidate.descriptor, 0, packed, index * DESCRIPTOR_LENGTH, DESCRIPTOR_LENGTH)
        }

        val used = HashSet<Int>()
        val matched = ArrayList<Pair<CircleFeatureAnchor, FeatureCandidate>>()
        anchors.forEach { anchor ->
            val index = ColmapSiftMatcher.match(anchor.descriptor, packed, candidates.size)
            if (index != null && index in candidates.indices && used.add(index)) {
                val candidate = candidates[index]
                val dx = candidate.x - anchor.x
                val dy = candidate.y - anchor.y
                val maxDisplacement = (searchRadius * 0.9f).coerceAtLeast(12f)
                if (kotlin.math.hypot(dx.toDouble(), dy.toDouble()) <= maxDisplacement.toDouble()) {
                    matched += anchor to candidate
                }
            }
        }
        val minimumMatches = maxOf(
            MIN_CIRCLE_SIFT_MATCHES,
            (anchors.size * CIRCLE_SIFT_MINIMUM_INLIER_RATIO).roundToInt()
        )
        if (matched.size < minimumMatches) return false

        val medianX = median(matched.map { it.second.x - it.first.x })
        val medianY = median(matched.map { it.second.y - it.first.y })
        val residuals = matched.map { pair ->
            kotlin.math.hypot(
                (pair.second.x - pair.first.x - medianX).toDouble(),
                (pair.second.y - pair.first.y - medianY).toDouble()
            ).toFloat()
        }
        val residualMedian = median(residuals)
        val residualLimit = maxOf(CIRCLE_SIFT_MINIMUM_RESIDUAL_PX, residualMedian * CIRCLE_SIFT_RESIDUAL_MULTIPLIER)
        val inlierMatches = matched.filterIndexed { index, _ -> residuals[index] <= residualLimit }
        if (inlierMatches.size < minimumMatches) return false

        val moveX = median(inlierMatches.map { it.second.x - it.first.x })
        val moveY = median(inlierMatches.map { it.second.y - it.first.y })
        val nextX = state.circleAnchorCenterX + moveX
        val nextY = state.circleAnchorCenterY + moveY
        if (nextX < 0f || nextY < 0f || nextX >= frame.cols() || nextY >= frame.rows()) return false
        val correctionLimit = if (state.status == MotionTrackStatus.LOST) {
            searchRadius
        } else {
            maxOf(12f, minOf(CIRCLE_SIFT_MAX_CORRECTION_PX, state.searchRadiusPx * 0.5f))
        }
        if (kotlin.math.hypot((nextX - state.x).toDouble(), (nextY - state.y).toDouble()) > correctionLimit) return false

        state.x = nextX
        state.y = nextY
        state.velocityX = state.velocityX * VELOCITY_SMOOTHING + moveX * (1f - VELOCITY_SMOOTHING)
        state.velocityY = state.velocityY * VELOCITY_SMOOTHING + moveY * (1f - VELOCITY_SMOOTHING)
        state.circleAnchorCenterX = nextX
        state.circleAnchorCenterY = nextY
        state.circleAnchors = inlierMatches.map { (_, candidate) ->
            CircleFeatureAnchor(candidate.x, candidate.y, candidate.descriptor.copyOf())
        }
        state.supportFeatures = inlierMatches.map { (_, candidate) -> Point(candidate.x.toDouble(), candidate.y.toDouble()) }
        state.confidence = (inlierMatches.size.toFloat() / anchors.size.coerceAtLeast(1)).coerceIn(0f, 1f)
        state.status = MotionTrackStatus.TRACKED
        state.lostFrames = 0
        return true
    }

    private fun extractCircleFeatures(frame: Mat, centerX: Float, centerY: Float, radius: Float): List<Point> {
        if (frame.empty()) return emptyList()
        val safeRadius = radius.roundToInt().coerceIn(12, min(frame.cols(), frame.rows()))
        val left = (centerX.roundToInt() - safeRadius).coerceAtLeast(0)
        val top = (centerY.roundToInt() - safeRadius).coerceAtLeast(0)
        val right = (centerX.roundToInt() + safeRadius + 1).coerceAtMost(frame.cols())
        val bottom = (centerY.roundToInt() + safeRadius + 1).coerceAtMost(frame.rows())
        if (right - left < 7 || bottom - top < 7) return emptyList()
        val region = frame.submat(Rect(left, top, right - left, bottom - top))
        val mask = Mat.zeros(region.rows(), region.cols(), CvType.CV_8UC1)
        val corners = MatOfPoint()
        try {
            Imgproc.circle(
                mask,
                Point((centerX - left).toDouble(), (centerY - top).toDouble()),
                safeRadius,
                Scalar(255.0),
                -1
            )
            Imgproc.goodFeaturesToTrack(
                region, corners, MAX_CIRCLE_FEATURES, CIRCLE_FEATURE_QUALITY,
                CIRCLE_FEATURE_MIN_DISTANCE, mask, 3, false, 0.04
            )
            return corners.toArray().map { Point(it.x + left, it.y + top) }
        } finally {
            region.release()
            mask.release()
            corners.release()
        }
    }

    private fun mergeCircleFeatures(tracked: List<Point>, detected: List<Point>): List<Point> {
        val merged = ArrayList<Point>(MAX_CIRCLE_FEATURES)
        for (candidate in tracked + detected) {
            val tooClose = merged.any { existing ->
                kotlin.math.hypot(existing.x - candidate.x, existing.y - candidate.y) < CIRCLE_FEATURE_MIN_DISTANCE
            }
            if (!tooClose) merged += candidate
            if (merged.size >= MAX_CIRCLE_FEATURES) break
        }
        return merged
    }

    private fun median(values: List<Float>): Float {
        if (values.isEmpty()) return 0f
        val sorted = values.sorted()
        return sorted[sorted.size / 2]
    }

    private data class SiftFrameFeatures(
        val keypoints: Array<KeyPoint>,
        val descriptors: Array<ByteArray>,
        val originX: Int,
        val originY: Int
    )

    private data class FeatureCandidate(
        val x: Float,
        val y: Float,
        val descriptor: ByteArray
    )

    private fun extractSiftFeatures(
        frame: Mat,
        centerX: Float,
        centerY: Float,
        radius: Float
    ): SiftFrameFeatures {
        // Extract only the local search region for this point. Multi-point tracking
        // keeps separate ROI feature pools in the same frame cache rather than
        // forcing a memory-heavy full-frame SIFT extraction on older devices.
        val padding = SIFT_ROI_PADDING
        val left = (centerX.roundToInt() - radius.roundToInt() - padding)
            .coerceIn(0, frame.cols() - 1)
        val top = (centerY.roundToInt() - radius.roundToInt() - padding)
            .coerceIn(0, frame.rows() - 1)
        val right = (centerX.roundToInt() + radius.roundToInt() + padding + 1)
            .coerceIn(left + 1, frame.cols())
        val bottom = (centerY.roundToInt() + radius.roundToInt() + padding + 1)
            .coerceIn(top + 1, frame.rows())
        val cacheKey = "$left:$top:$right:$bottom"
        val frameCache = siftFeatureCache.getOrPut(frame) { HashMap() }
        frameCache[cacheKey]?.let { return it }
        val region = frame.submat(Rect(left, top, right - left, bottom - top))
        val keypoints = MatOfKeyPoint()
        val descriptors = Mat()
        val mask = Mat()
        try {
            featureExtractor.detectAndCompute(region, mask, keypoints, descriptors)
            val detected = keypoints.toArray()
            val rows = Array(descriptors.rows()) { row ->
                ByteArray(DESCRIPTOR_LENGTH).also { data ->
                    check(descriptors.get(row, 0, data) == DESCRIPTOR_LENGTH)
                }
            }
            return SiftFrameFeatures(detected, rows, left, top).also { frameCache[cacheKey] = it }
        } finally {
            region.release()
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
            val featureX = keypoint.pt.x.toFloat() + features.originX
            val featureY = keypoint.pt.y.toFloat() + features.originY
            val dx = featureX - x
            val dy = featureY - y
            val distance = dx * dx + dy * dy
            if (distance <= bestDistance) {
                bestDistance = distance
                best = FeatureCandidate(featureX, featureY, features.descriptors[index])
            }
        }
        return best
    }

    private fun matchSiftFeature(state: PointState, features: SiftFrameFeatures, frame: Mat): Boolean {
        val anchor = state.descriptor ?: return false
        val radius = (state.searchRadiusPx + state.lostFrames * REACQUIRE_RADIUS_STEP)
            .coerceAtMost(MAX_REACQUIRE_RADIUS.toFloat())
        val candidates = ArrayList<FeatureCandidate>()
        features.keypoints.forEachIndexed { index, keypoint ->
            val featureX = keypoint.pt.x.toFloat() + features.originX
            val featureY = keypoint.pt.y.toFloat() + features.originY
            val dx = featureX - state.x
            val dy = featureY - state.y
            if (dx * dx + dy * dy <= radius * radius) {
                candidates += FeatureCandidate(featureX, featureY, features.descriptors[index])
            }
        }
        if (candidates.size < 2) return false
        val candidateDescriptors = ByteArray(candidates.size * DESCRIPTOR_LENGTH)
        candidates.forEachIndexed { index, candidate ->
            System.arraycopy(candidate.descriptor, 0, candidateDescriptors, index * DESCRIPTOR_LENGTH, DESCRIPTOR_LENGTH)
        }
        val matchedIndex = ColmapSiftMatcher.match(anchor, candidateDescriptors, candidates.size) ?: return false
        val matched = candidates.getOrNull(matchedIndex) ?: return false
        val candidateX = matched.x + state.featureOffsetX
        val candidateY = matched.y + state.featureOffsetY
        val candidate = Point(candidateX.toDouble(), candidateY.toDouble())
        if (!isMotionPlausible(state, candidate) ||
            !isAppearanceConsistent(state, frame, candidate)
        ) return false
        state.velocityX = candidateX - state.x
        state.velocityY = candidateY - state.y
        state.x = candidateX
        state.y = candidateY
        state.descriptor = matched.descriptor.copyOf()
        state.confidence = 0.9f
        state.lostFrames = 0
        return true
    }

    private fun refreshTemplate(state: PointState, frame: Mat, frameIndex: Int) {
        val left = (state.x.roundToInt() - state.templateOffsetX.roundToInt())
            .coerceIn(0, frame.cols() - state.template.cols())
        val top = (state.y.roundToInt() - state.templateOffsetY.roundToInt())
            .coerceIn(0, frame.rows() - state.template.rows())
        val currentPatch = frame.submat(Rect(left, top, state.template.cols(), state.template.rows()))
        try {
            // A low blend factor makes the reference follow slow appearance changes
            // while retaining most of the original texture used for reacquisition.
            Core.addWeighted(
                state.template,
                1.0 - TEMPLATE_REFRESH_ALPHA,
                currentPatch,
                TEMPLATE_REFRESH_ALPHA,
                0.0,
                state.template
            )
            state.lastTemplateUpdateFrame = frameIndex
        } finally {
            currentPatch.release()
        }
    }

    /** Reject LK/SIFT/template candidates that jump away from the target's predicted path. */
    private fun isMotionPlausible(state: PointState, candidate: Point): Boolean {
        val predictionX = state.x + state.velocityX
        val predictionY = state.y + state.velocityY
        val lostAllowance = min(state.lostFrames, 3) * LOST_MOTION_ALLOWANCE_PX
        val tolerance = maxOf(MIN_MOTION_TOLERANCE_PX, state.searchRadiusPx * MOTION_TOLERANCE_FACTOR) + lostAllowance
        return kotlin.math.hypot(candidate.x - predictionX.toDouble(), candidate.y - predictionY.toDouble()) <= tolerance.toDouble()
    }

    /**
     * Keep an immutable first-frame appearance anchor. The adaptive patch may follow
     * gradual lighting changes, but it must never be allowed to redefine the target
     * after an LK/SIFT jump onto a different object.
     */
    private fun isAppearanceConsistent(state: PointState, frame: Mat, candidate: Point): Boolean {
        val left = (candidate.x.roundToInt() - state.templateOffsetX.roundToInt())
            .coerceIn(0, frame.cols() - state.referenceTemplate.cols())
        val top = (candidate.y.roundToInt() - state.templateOffsetY.roundToInt())
            .coerceIn(0, frame.rows() - state.referenceTemplate.rows())
        val patch = frame.submat(Rect(left, top, state.referenceTemplate.cols(), state.referenceTemplate.rows()))
        val score = Mat()
        try {
            Imgproc.matchTemplate(patch, state.referenceTemplate, score, Imgproc.TM_CCOEFF_NORMED)
            val value = score.get(0, 0)?.firstOrNull() ?: Double.NaN
            return value.isFinite() && value >= MIN_ANCHOR_APPEARANCE_SCORE
        } finally {
            patch.release()
            score.release()
        }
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

            // Reject ambiguous peaks (e.g. repeated windows, tiles, or fence patterns).
            // Suppress a small neighborhood around the best match, then compare the
            // strongest independent alternative before accepting a reacquisition.
            val secondScores = scores.clone()
            try {
                val peakX = best.maxLoc.x.roundToInt().coerceIn(0, scores.cols() - 1)
                val peakY = best.maxLoc.y.roundToInt().coerceIn(0, scores.rows() - 1)
                val suppressRadius = maxOf(2, min(state.template.cols(), state.template.rows()) / 4)
                val suppressLeft = (peakX - suppressRadius).coerceAtLeast(0)
                val suppressTop = (peakY - suppressRadius).coerceAtLeast(0)
                val suppressRight = (peakX + suppressRadius + 1).coerceAtMost(scores.cols())
                val suppressBottom = (peakY + suppressRadius + 1).coerceAtMost(scores.rows())
                val suppressed = secondScores.submat(
                    Rect(suppressLeft, suppressTop, suppressRight - suppressLeft, suppressBottom - suppressTop)
                )
                try {
                    suppressed.setTo(org.opencv.core.Scalar(-1.0))
                } finally {
                    suppressed.release()
                }
                val secondBest = Core.minMaxLoc(secondScores).maxVal
                if (secondBest.isFinite() &&
                    best.maxVal - secondBest < MIN_REACQUIRE_PEAK_MARGIN
                ) return false
            } finally {
                secondScores.release()
            }

            val candidateX = (left + best.maxLoc.x + state.templateOffsetX).toFloat()
            val candidateY = (top + best.maxLoc.y + state.templateOffsetY).toFloat()
            val candidate = Point(candidateX.toDouble(), candidateY.toDouble())
            if (!isMotionPlausible(state, candidate) ||
                !isAppearanceConsistent(state, frame, candidate)
            ) return false
            state.velocityX = candidateX - state.x
            state.velocityY = candidateY - state.y
            state.x = candidateX
            state.y = candidateY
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
        siftFeatureCache.clear()
        points.forEach { it.template.release(); it.referenceTemplate.release() }
        points = emptyList()
        previousFrameIndex = -1
    }

    private fun requireGrayFrame(frame: Mat) {
        require(!frame.empty() && frame.type() == CvType.CV_8UC1) {
            "Motion tracking requires a non-empty 8-bit grayscale frame."
        }
    }

    private companion object {
        const val MIN_CIRCLE_FEATURES = 3
        const val MIN_CIRCLE_SIFT_MATCHES = 3
        const val CIRCLE_SIFT_SEED_RADIUS = 6f
        const val MAX_CIRCLE_FEATURES = 48
        const val CIRCLE_FEATURE_QUALITY = 0.01
        const val CIRCLE_FEATURE_MIN_DISTANCE = 4.0
        const val CIRCLE_MIN_INLIER_RATIO = 0.25f
        const val CIRCLE_SIFT_MINIMUM_INLIER_RATIO = 0.25f
        const val CIRCLE_SIFT_MINIMUM_RESIDUAL_PX = 2.5f
        const val CIRCLE_SIFT_RESIDUAL_MULTIPLIER = 2.5f
        const val CIRCLE_SIFT_MAX_CORRECTION_PX = 18f
        const val DEFAULT_WINDOW_SIZE = 21
        const val DEFAULT_PYRAMID_LEVELS = 3
        const val DEFAULT_MAXIMUM_PATCH_ERROR = 45f
        const val MAX_FORWARD_BACKWARD_ERROR_PX = 1.5
        const val TEMPLATE_SIZE = 15
        const val REACQUIRE_RADIUS_STEP = 12
        const val MAX_REACQUIRE_RADIUS = 240
        const val MIN_REACQUIRE_SCORE = 0.82
        const val MIN_REACQUIRE_PEAK_MARGIN = 0.045
        const val MIN_ANCHOR_APPEARANCE_SCORE = 0.38
        const val MIN_MOTION_TOLERANCE_PX = 18f
        const val MOTION_TOLERANCE_FACTOR = 0.8f
        const val LOST_MOTION_ALLOWANCE_PX = 6f
        const val VELOCITY_SMOOTHING = 0.65f
        const val TEMPLATE_REFRESH_MIN_CONFIDENCE = 0.65f
        const val TEMPLATE_REFRESH_INTERVAL_FRAMES = 5
        const val TEMPLATE_REFRESH_ALPHA = 0.08
        const val MAXIMUM_SIFT_FEATURES = 1000
        const val SIFT_RETRY_INTERVAL_FRAMES = 3
        const val SIFT_VERIFY_INTERVAL_FRAMES = 5
        const val SIFT_MIN_RETRY_INTERVAL_FRAMES = 2
        const val SIFT_ASSIST_CONFIDENCE = 0.62f
        const val SIFT_ROI_PADDING = 24
        const val DESCRIPTOR_LENGTH = 128
    }
}
