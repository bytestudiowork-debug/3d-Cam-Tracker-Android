package com.trackstudio.app.motion

import com.trackstudio.app.motion.model.MotionTrackObservation
import com.trackstudio.app.motion.model.MotionTrackStatus
import com.trackstudio.app.motion.model.MotionTrackingResult
import org.junit.Assert.assertEquals
import org.junit.Test

class MotionTrackModelTest {
    @Test
    fun resultCountsTrackedAndLostPoints() {
        val result = MotionTrackingResult(
            frameIndex = 12,
            observations = listOf(
                MotionTrackObservation("point-a", 12, 20f, 30f, 0.9f, MotionTrackStatus.TRACKED),
                MotionTrackObservation("point-b", 12, 50f, 60f, 0f, MotionTrackStatus.LOST)
            )
        )

        assertEquals(1, result.trackedCount)
        assertEquals(1, result.lostCount)
    }

    @Test(expected = IllegalArgumentException::class)
    fun resultRejectsDuplicatePointIds() {
        MotionTrackingResult(
            frameIndex = 4,
            observations = listOf(
                MotionTrackObservation("same", 4, 1f, 2f, 1f, MotionTrackStatus.TRACKED),
                MotionTrackObservation("same", 4, 3f, 4f, 1f, MotionTrackStatus.TRACKED)
            )
        )
    }
}
