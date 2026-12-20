package com.trackstudio.app.data.io

import com.trackstudio.app.data.model.ProxyResolution
import org.junit.Assert.assertEquals
import org.junit.Test

class VideoProxyPolicyTest {
    @Test
    fun viewerProxyIsAtLeastAsLargeAsTrackingProxy() {
        assertEquals(1f, VideoProxyPolicy.recommendedViewerScale(1920, 1080, 1f))
        assertEquals(0.5f, VideoProxyPolicy.recommendedViewerScale(3840, 2160, 0.25f))
    }

    @Test
    fun trackingScaleMatchesPowerOfTwoImageSequenceSampling() {
        assertEquals(1f, VideoProxyPolicy.recommendedTrackingScale(1920, 1080, 1920))
        assertEquals(0.5f, VideoProxyPolicy.recommendedTrackingScale(3840, 2160, 1920))
        assertEquals(0.25f, VideoProxyPolicy.recommendedTrackingScale(7680, 4320, 1920))
        assertEquals(0.25f, VideoProxyPolicy.recommendedTrackingScale(3840, 2160, 1280))
    }

    @Test
    fun fullHdVideoKeepsFullWorkingResolution() {
        assertEquals(
            ProxyResolution.FULL,
            VideoProxyPolicy.recommendedResolution(
                width = 1920, height = 1080, durationUs = 30_000_000L,
                frameCount = 900, sizeBytes = 120_000_000L
            )
        )
    }

    @Test
    fun fourKVideoUsesHalfResolution() {
        assertEquals(
            ProxyResolution.HALF,
            VideoProxyPolicy.recommendedResolution(
                width = 3840, height = 2160, durationUs = 90_000_000L,
                frameCount = 2_700, sizeBytes = 500_000_000L
            )
        )
    }

    @Test
    fun eightKVideoUsesQuarterResolution() {
        assertEquals(
            ProxyResolution.QUARTER,
            VideoProxyPolicy.recommendedResolution(
                width = 7680, height = 4320, durationUs = 90_000_000L,
                frameCount = 2_700, sizeBytes = 500_000_000L
            )
        )
    }

    @Test
    fun video720pKeepsFullResolutionForFeatureDetail() {
        assertEquals(
            ProxyResolution.FULL,
            VideoProxyPolicy.recommendedResolution(
                width = 1280, height = 720, durationUs = 180_000_000L,
                frameCount = 5_400, sizeBytes = 300_000_000L
            )
        )
    }
}
