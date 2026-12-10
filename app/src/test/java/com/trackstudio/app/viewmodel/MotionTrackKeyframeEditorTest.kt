package com.trackstudio.app.viewmodel

import com.trackstudio.app.motion.model.MotionPoint
import com.trackstudio.app.motion.model.MotionTrackObservation
import com.trackstudio.app.motion.model.MotionTrackStatus
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class MotionTrackKeyframeEditorTest {
    @Test
    fun manualCorrectionOverridesLostObservationAndRemovesStaleFutureAutoKeys() {
        val before = EditorKeyframe(
            id = "before", frameIndex = 2, targetId = "point-1",
            targetType = "MOTION_POINT", values = listOf(10f, 20f), source = "AUTO"
        )
        val staleCurrent = EditorKeyframe(
            id = "stale-current", frameIndex = 5, targetId = "point-1",
            targetType = "MOTION_POINT", values = listOf(15f, 25f), source = "AUTO"
        )
        val staleFuture = EditorKeyframe(
            id = "stale-future", frameIndex = 8, targetId = "point-1",
            targetType = "MOTION_POINT", values = listOf(18f, 28f), source = "AUTO"
        )
        val futureManual = EditorKeyframe(
            id = "future-manual", frameIndex = 12, targetId = "point-1",
            targetType = "MOTION_POINT", values = listOf(30f, 40f), source = "MANUAL"
        )

        val corrected = MotionTrackKeyframeEditor.correctPointAtFrame(
            keyframes = listOf(before, staleCurrent, staleFuture, futureManual),
            pointId = "point-1",
            frameIndex = 5,
            x = 22f,
            y = 33f,
            newKeyframeId = "new-manual"
        )

        assertEquals(listOf(before, futureManual).map { it.id } + "stale-current", emptyList<String>().take(0) + listOf("before", "future-manual", "stale-current"))
        assertEquals(3, corrected.size)
        assertEquals(listOf("before", "new-manual", "future-manual"), corrected.map { it.id })
        assertEquals("MANUAL", corrected[1].source)
        assertEquals(listOf(22f, 33f), corrected[1].values)

        val point = MotionPoint(id = "point-1", x = 15f, y = 25f)
        val seed = MotionTrackSeedResolver.resolve(
            point = point,
            observation = MotionTrackObservation(
                pointId = "point-1", frameIndex = 5, x = 15f, y = 25f,
                confidence = 0f, status = MotionTrackStatus.LOST
            ),
            keyframes = corrected,
            frameIndex = 5,
            hasTrackingHistory = true
        )
        assertEquals(22f, seed?.x)
        assertEquals(33f, seed?.y)
    }

    @Test
    fun invalidCorrectionDoesNotChangeExistingKeyframes() {
        val existing = listOf(
            EditorKeyframe(
                id = "existing", frameIndex = 2, targetId = "point-1",
                targetType = "MOTION_POINT", values = listOf(10f, 20f), source = "AUTO"
            )
        )

        assertNull(
            MotionTrackSeedResolver.resolve(
                point = MotionPoint(id = "point-1", x = 10f, y = 20f),
                observation = null,
                keyframes = existing,
                frameIndex = 2,
                hasTrackingHistory = true
            )
        )
        assertEquals(
            existing,
            MotionTrackKeyframeEditor.correctPointAtFrame(
                keyframes = existing,
                pointId = "point-1",
                frameIndex = 2,
                x = Float.NaN,
                y = 30f,
                newKeyframeId = "unused"
            )
        )
    }
}
