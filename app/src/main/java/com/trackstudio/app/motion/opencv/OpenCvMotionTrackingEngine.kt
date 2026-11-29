package com.trackstudio.app.motion.opencv

import com.trackstudio.app.motion.api.MotionTrackingEngine
import com.trackstudio.app.motion.model.MotionPoint
import com.trackstudio.app.motion.model.MotionTrackObservation
import com.trackstudio.app.motion.model.MotionTrackStatus
import com.trackstudio.app.motion.model.MotionTrackingResult
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfByte
import org.opencv.core.MatOfFloat
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Size
import org.opencv.core.TermCriteria
import org.opencv.video.Video

/**
 * Sparse optical-flow implementation for manually selected 2D points.
 *
 * It is intentionally isolated from camera reconstruction: it consumes consecutive
 * grayscale frames and produces image-space trajectories only.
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
        var status: MotionTrackStatus
    )

    private var previousFrame: Mat? = null
    private var points: List<PointState> = emptyList()
    private var previousFrameIndex = -1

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
        previousFrame = firstFrame.clone()
        points = selectedPoints.map {
            PointState(it.id, it.x, it.y, 1f, MotionTrackStatus.TRACKED)
        }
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
                        location.x < frame.cols().toDouble() &&
                        location.y < frame.rows().toDouble()

                    if (isValid) {
                        state.x = location!!.x.toFloat()
                        state.y = location.y.toFloat()
                        state.confidence = (1f - error!! / maximumPatchError).coerceIn(0f, 1f)
                    } else {
                        state.status = MotionTrackStatus.LOST
                        state.confidence = 0f
                    }
                }
            } finally {
                previousPoints.release()
                nextPoints.release()
                status.release()
                errors.release()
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

    @Synchronized
    override fun reset() {
        previousFrame?.release()
        previousFrame = null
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
    }
}
