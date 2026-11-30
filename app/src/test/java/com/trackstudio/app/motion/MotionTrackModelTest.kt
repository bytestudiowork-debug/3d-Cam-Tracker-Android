package com.trackstudio.app.motion

import com.trackstudio.app.motion.model.MotionTrackObservation
import com.trackstudio.app.motion.model.MotionTrackStatus
import com.trackstudio.app.motion.model.MotionTrackingResult
import com.trackstudio.app.motion.model.MotionTrackHistory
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

    @Test
    fun retrackingOnePointPreservesOtherPointsAndReplacesOnlyItsFuture() {
        val history = mapOf(
            0 to listOf(MotionTrackObservation("a", 0, 1f, 1f, 1f, MotionTrackStatus.TRACKED),
                MotionTrackObservation("b", 0, 2f, 2f, 1f, MotionTrackStatus.TRACKED),
                MotionTrackObservation("c", 0, 3f, 3f, 1f, MotionTrackStatus.TRACKED)),
            1 to listOf(MotionTrackObservation("a", 1, 4f, 1f, 1f, MotionTrackStatus.TRACKED),
                MotionTrackObservation("b", 1, 5f, 2f, 1f, MotionTrackStatus.TRACKED),
                MotionTrackObservation("c", 1, 6f, 3f, 0f, MotionTrackStatus.LOST)),
            2 to listOf(MotionTrackObservation("a", 2, 7f, 1f, 1f, MotionTrackStatus.TRACKED),
                MotionTrackObservation("b", 2, 8f, 2f, 1f, MotionTrackStatus.TRACKED),
                MotionTrackObservation("c", 2, 6f, 3f, 0f, MotionTrackStatus.LOST))
        )
        val seed = MotionTrackObservation("c", 0, 30f, 30f, 1f, MotionTrackStatus.TRACKED)
        val restarted = MotionTrackHistory.beginRetrack(history, setOf("c"), 0, listOf(seed))
        assertEquals(history[0]!!.filterNot { it.pointId == "c" } + seed, restarted[0])
        assertEquals(history[1]!!.filterNot { it.pointId == "c" }, restarted[1])
        assertEquals(history[2]!!.filterNot { it.pointId == "c" }, restarted[2])
        val next = MotionTrackObservation("c", 1, 31f, 30f, 0.95f, MotionTrackStatus.TRACKED)
        val merged = MotionTrackHistory.mergeFrame(restarted, setOf("c"), 1, listOf(next))
        assertEquals(history[1]!!.filterNot { it.pointId == "c" } + next, merged[1])
        assertEquals(history[2]!!.filterNot { it.pointId == "c" }, merged[2])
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
