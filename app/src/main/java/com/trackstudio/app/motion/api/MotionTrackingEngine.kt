package com.trackstudio.app.motion.api

import com.trackstudio.app.motion.model.MotionPoint
import com.trackstudio.app.motion.model.MotionTrackingResult
import org.opencv.core.Mat

/**
 * Independent 2D point-tracking contract.
 *
 * Frames passed to this API must be grayscale CV_8UC1 matrices. The engine does not own
 * the caller's frame; it keeps and releases only its own working copy.
 */
interface MotionTrackingEngine : AutoCloseable {
    fun initialize(
        firstFrame: Mat,
        selectedPoints: List<MotionPoint>,
        firstFrameIndex: Int = 0
    )

    fun trackNext(frame: Mat, frameIndex: Int): MotionTrackingResult

    fun reset()

    override fun close() = reset()
}
