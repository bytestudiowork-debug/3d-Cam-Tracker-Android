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
    
    @Test
    fun prefersCurrentFrameTrackingSampleEvenWhenTrackingFlagIsNotAvailable() {
        val seeds = listOf(PlanarPoint(10.0, 20.0), PlanarPoint(30.0, 40.0))
        val tracked = listOf(PlanarPoint(15.0, 25.0), PlanarPoint(35.0, 45.0))
        val keyframe = EditorKeyframe(
            id = "seed", frameIndex = 0, targetId = "planar-surface",
            targetType = "PLANAR_SURFACE", values = listOf(10f, 20f, 30f, 40f),
            source = "MANUAL"
        )

        assertEquals(
            tracked,
            PlanarTrackDisplayResolver.resolve(
                frameIndex = 3,
                frameBoundaries = mapOf(3 to tracked),
                keyframes = listOf(keyframe),
                manualSeedPoints = seeds
            )
        )
    }

    @Test
    fun usesKeyframedTrajectoryBeforeStaticSeedsWhenCurrentFrameWasLost() {
        val seeds = listOf(PlanarPoint(10.0, 20.0), PlanarPoint(30.0, 40.0))
        val before = EditorKeyframe(
            id = "seed", frameIndex = 0, targetId = "planar-surface",
            targetType = "PLANAR_SURFACE", values = listOf(10f, 20f, 30f, 40f),
            source = "MANUAL"
        )
        val after = EditorKeyframe(
            id = "tracked-4", frameIndex = 4, targetId = "planar-surface",
            targetType = "PLANAR_SURFACE", values = listOf(18f, 28f, 38f, 48f),
            source = "AUTO"
        )

        assertEquals(
            listOf(PlanarPoint(14.0, 24.0), PlanarPoint(34.0, 44.0)),
            PlanarTrackDisplayResolver.resolve(
                frameIndex = 2,
                frameBoundaries = emptyMap(),
                keyframes = listOf(before, after),
                manualSeedPoints = seeds
            )
        )
    }

    @Test
    fun fallsBackToManualSeedsBeforeAnyTrackingDataExists() {
        val seeds = listOf(PlanarPoint(10.0, 20.0), PlanarPoint(30.0, 40.0))
        assertEquals(
            seeds,
            PlanarTrackDisplayResolver.resolve(
                frameIndex = 0,
                frameBoundaries = emptyMap(),
                keyframes = emptyList(),
                manualSeedPoints = seeds
            )
        )
    }
}
