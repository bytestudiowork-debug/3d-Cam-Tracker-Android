package com.trackstudio.app.data.io

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class VideoImportProbeTimingTest {
    @Test fun medianIgnoresLongVfrOutlier() {
        assertEquals(33_333L, VideoImportProbe.medianPositiveDelta(
            listOf(0L, 33_333L, 66_666L, 99_999L, 233_332L)
        ))
    }

    @Test fun fewerThanThreeSamplesHasNoStableMedian() {
        assertNull(VideoImportProbe.medianPositiveDelta(listOf(0L, 33_333L)))
    }

    @Test fun duplicateTimestampsAreIgnored() {
        assertEquals(40_000L, VideoImportProbe.medianPositiveDelta(
            listOf(0L, 40_000L, 40_000L, 80_000L, 200_000L)
        ))
    }

    @Test fun frameCountEstimateUsesSafePositiveBounds() {
        assertEquals(30, VideoImportProbe.estimatedFrameCount(999_990L, 33_333L))
        assertEquals(1, VideoImportProbe.estimatedFrameCount(0L, 0L))
    }
}
