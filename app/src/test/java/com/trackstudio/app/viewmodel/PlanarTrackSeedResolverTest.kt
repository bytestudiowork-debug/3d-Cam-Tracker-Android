package com.trackstudio.app.viewmodel

import com.trackstudio.app.tracking.PlanarPoint
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class PlanarTrackSeedResolverTest {
    @Test
    fun resolvesPartialManualCircleSearchSeedsWhenExplicitlyRequested() {
        val keyframe = EditorKeyframe(
            id = "manual-seed",
            frameIndex = 4,
            targetId = "planar-surface",
            targetType = "PLANAR_SURFACE",
            values = listOf(12f, 18f, 42f, 55f),
            source = "MANUAL"
        )

        val points = PlanarTrackSeedResolver.resolve(
            frameIndex = 4,
            frameBoundaries = emptyMap(),
            keyframes = listOf(keyframe),
            minimumPointCount = 1
        )

        assertEquals(listOf(PlanarPoint(12.0, 18.0), PlanarPoint(42.0, 55.0)), points)
    }

    @Test
    fun keepsThreePointMinimumForNormalSurfaceResolution() {
        val keyframe = EditorKeyframe(
            id = "partial-seed",
            frameIndex = 4,
            targetId = "planar-surface",
            targetType = "PLANAR_SURFACE",
            values = listOf(12f, 18f),
            source = "MANUAL"
        )

        assertNull(
            PlanarTrackSeedResolver.resolve(
                frameIndex = 4,
                frameBoundaries = emptyMap(),
                keyframes = listOf(keyframe)
            )
        )
    }
}
