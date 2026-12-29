package com.trackstudio.app.data.io

import org.junit.Assert.assertEquals
import org.junit.Test

class VideoFrameTimelineTest {
    @Test
    fun sortsDecodeOrderedSamplesIntoPresentationOrder() {
        val timeline = VideoFrameTimeline.fromPresentationTimesUs(
            longArrayOf(1_080_000L, 1_000_000L, 1_040_000L, 1_120_000L)
        )

        assertEquals(4, timeline.frameCount)
        assertEquals(1_000_000L, timeline.presentationTimeUsForFrame(0))
        assertEquals(1_040_000L, timeline.presentationTimeUsForFrame(1))
        assertEquals(1_080_000L, timeline.presentationTimeUsForFrame(2))
        assertEquals(1_120_000L, timeline.presentationTimeUsForFrame(3))
    }

    @Test
    fun mapsVariableFrameRatePositionsUsingActualPresentationTimes() {
        val timeline = VideoFrameTimeline.fromPresentationTimesUs(
            longArrayOf(2_000_000L, 2_040_000L, 2_120_000L, 2_300_000L)
        )

        assertEquals(0, timeline.frameIndexAtPositionMs(0L))
        assertEquals(1, timeline.frameIndexAtPositionMs(60L))
        assertEquals(2, timeline.frameIndexAtPositionMs(200L))
        assertEquals(3, timeline.frameIndexAtPositionMs(301L))
        assertEquals(300L, timeline.positionMsForFrame(3))
    }

    @Test
    fun clampsTimelinePositionToFirstAndLastFrames() {
        val timeline = VideoFrameTimeline.fromPresentationTimesUs(
            longArrayOf(5_000_000L, 5_033_333L, 5_066_666L)
        )

        assertEquals(0, timeline.frameIndexAtPositionMs(-100L))
        assertEquals(2, timeline.frameIndexAtPositionMs(10_000L))
    }

    @Test
    fun clampsFrameRequestsToTimelineBounds() {
        val timeline = VideoFrameTimeline.fromPresentationTimesUs(longArrayOf(100L, 200L))

        assertEquals(100L, timeline.presentationTimeUsForFrame(-1))
        assertEquals(200L, timeline.presentationTimeUsForFrame(99))
    }
}
