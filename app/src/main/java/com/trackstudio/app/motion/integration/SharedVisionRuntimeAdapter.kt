package com.trackstudio.app.motion.integration

import com.trackstudio.app.motion.api.MotionTrackingEngine
import com.trackstudio.app.motion.opencv.OpenCvMotionTrackingEngine
import com.trackstudio.app.tracking.OpenCvRuntime

/**
 * Entry point from the motion feature into the application's shared vision runtime.
 *
 * The motion feature owns its tracking state and lifecycle; runtime initialization and
 * native vision dependencies remain shared with the rest of the application.
 */
object SharedVisionRuntimeAdapter {
    fun createMotionTrackingEngine(): MotionTrackingEngine {
        check(OpenCvRuntime.ensureLoaded()) {
            "The shared computer-vision runtime could not be initialized."
        }
        return OpenCvMotionTrackingEngine()
    }
}
