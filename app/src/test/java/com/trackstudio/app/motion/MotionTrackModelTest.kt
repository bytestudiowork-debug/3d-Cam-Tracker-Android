package com.trackstudio.app.motion

import com.trackstudio.app.motion.model.MotionTrackObservation
import com.trackstudio.app.motion.model.MotionTrackStatus
import com.trackstudio.app.motion.model.MotionTrackingResult
import com.trackstudio.app.motion.model.MotionTrackHistory
import com.trackstudio.app.motion.model.MotionPoint
import com.trackstudio.app.viewmodel.EditorKeyframe
import com.trackstudio.app.viewmodel.MotionTrackSeedResolver
import com.trackstudio.app.viewmodel.PlanarTrackSeedResolver
import com.trackstudio.app.tracking.PlanarPoint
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

    @Test
    fun boundedRetrackPreservesPointsAndHistoryAfterTheSelectedRange() {
        val history = mapOf(
            0 to listOf(
                MotionTrackObservation("a", 0, 1f, 1f, 1f, MotionTrackStatus.TRACKED),
                MotionTrackObservation("b", 0, 2f, 2f, 1f, MotionTrackStatus.TRACKED)
            ),
            1 to listOf(
                MotionTrackObservation("a", 1, 3f, 1f, 1f, MotionTrackStatus.TRACKED),
                MotionTrackObservation("b", 1, 4f, 2f, 1f, MotionTrackStatus.TRACKED)
            ),
            2 to listOf(
                MotionTrackObservation("a", 2, 5f, 1f, 1f, MotionTrackStatus.TRACKED),
                MotionTrackObservation("b", 2, 6f, 2f, 1f, MotionTrackStatus.TRACKED)
            ),
            3 to listOf(
                MotionTrackObservation("a", 3, 7f, 1f, 1f, MotionTrackStatus.TRACKED),
                MotionTrackObservation("b", 3, 8f, 2f, 1f, MotionTrackStatus.TRACKED)
            )
        )
        val seed = MotionTrackObservation("a", 0, 10f, 10f, 1f, MotionTrackStatus.TRACKED)
        val restarted = MotionTrackHistory.beginRetrack(history, setOf("a"), 0, listOf(seed), 2)

        assertEquals(history[0]!!.filterNot { it.pointId == "a" } + seed, restarted[0])
        assertEquals(history[1]!!.filterNot { it.pointId == "a" }, restarted[1])
        assertEquals(history[2]!!.filterNot { it.pointId == "a" }, restarted[2])
        assertEquals(history[3], restarted[3])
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

    @Test
    fun exactManualKeyframeOverridesLostObservationWhenRestarting() {
        val point = MotionPoint("p", 12f, 18f)
        val lost = MotionTrackObservation("p", 20, 900f, 700f, 0f, MotionTrackStatus.LOST)
        val manual = EditorKeyframe(
            id = "manual-p-20", frameIndex = 20, targetId = "p",
            targetType = "MOTION_POINT", values = listOf(44f, 55f), source = "MANUAL"
        )

        val seed = MotionTrackSeedResolver.resolve(point, lost, listOf(manual), 20, true)

        assertEquals(44f, seed?.x)
        assertEquals(55f, seed?.y)
    }

    @Test
    fun lostObservationIsNotUsedWithoutAnExactManualKeyframe() {
        val point = MotionPoint("p", 12f, 18f)
        val lost = MotionTrackObservation("p", 20, 900f, 700f, 0f, MotionTrackStatus.LOST)
        val olderManual = EditorKeyframe(
            id = "manual-p-10", frameIndex = 10, targetId = "p",
            targetType = "MOTION_POINT", values = listOf(44f, 55f), source = "MANUAL"
        )

        val seed = MotionTrackSeedResolver.resolve(point, lost, listOf(olderManual), 20, true)

        assertEquals(null, seed)
    }

    @Test
    fun trackedObservationRemainsTheSeedWhenNoManualKeyframeExists() {
        val point = MotionPoint("p", 12f, 18f)
        val tracked = MotionTrackObservation("p", 20, 31f, 42f, 0.9f, MotionTrackStatus.TRACKED)

        val seed = MotionTrackSeedResolver.resolve(point, tracked, emptyList(), 20, true)

        assertEquals(31f, seed?.x)
        assertEquals(42f, seed?.y)
    }


    @Test
    fun exactManualPlanarKeyframeOverridesStaleCachedFrameAndAutoSamples() {
        val manual = EditorKeyframe(
            id = "planar-manual-20", frameIndex = 20, targetId = "planar-surface",
            targetType = "PLANAR_SURFACE", values = listOf(40f, 50f, 140f, 50f, 140f, 150f, 40f, 150f),
            source = "MANUAL"
        )
        val staleFrame = mapOf(20 to listOf(
            PlanarPoint(900.0, 800.0), PlanarPoint(1000.0, 800.0),
            PlanarPoint(1000.0, 900.0), PlanarPoint(900.0, 900.0)
        ))

        val seed = PlanarTrackSeedResolver.resolve(
            frameIndex = 20,
            frameBoundaries = staleFrame,
            keyframes = listOf(manual),
            minimumPointCount = 4
        )

        assertEquals(listOf(
            PlanarPoint(40.0, 50.0), PlanarPoint(140.0, 50.0),
            PlanarPoint(140.0, 150.0), PlanarPoint(40.0, 150.0)
        ), seed)
    }

    @Test
    fun planarSeedUsesTrackedFrameWhenThereIsNoManualKeyframe() {
        val tracked = listOf(
            PlanarPoint(10.0, 20.0), PlanarPoint(110.0, 20.0),
            PlanarPoint(110.0, 120.0), PlanarPoint(10.0, 120.0)
        )

        val seed = PlanarTrackSeedResolver.resolve(
            frameIndex = 12,
            frameBoundaries = mapOf(12 to tracked),
            keyframes = emptyList(),
            minimumPointCount = 4
        )

        assertEquals(tracked, seed)
    }

    @Test
    fun completeFourPointBoundaryWinsOverStaleThreePointManualKeyframe() {
        val staleThreePointKeyframe = EditorKeyframe(
            id = "planar-three-point", frameIndex = 20, targetId = "planar-surface",
            targetType = "PLANAR_SURFACE", values = listOf(10f, 10f, 110f, 10f, 110f, 110f),
            source = "MANUAL"
        )
        val completeBoundary = listOf(
            PlanarPoint(20.0, 20.0), PlanarPoint(120.0, 20.0),
            PlanarPoint(120.0, 120.0), PlanarPoint(20.0, 120.0)
        )

        val seed = PlanarTrackSeedResolver.resolve(
            frameIndex = 20,
            frameBoundaries = mapOf(20 to completeBoundary),
            keyframes = listOf(staleThreePointKeyframe),
            minimumPointCount = 4
        )

        assertEquals(completeBoundary, seed)
    }

    @Test
    fun planarSeedInterpolatesCompatibleKeyframesAtRestartFrame() {
        val first = EditorKeyframe(
            id = "planar-10", frameIndex = 10, targetId = "planar-surface",
            targetType = "PLANAR_SURFACE", values = listOf(0f, 0f, 100f, 0f, 100f, 100f, 0f, 100f),
            source = "MANUAL"
        )
        val last = first.copy(
            id = "planar-20", frameIndex = 20,
            values = listOf(20f, 10f, 120f, 10f, 120f, 110f, 20f, 110f)
        )

        val seed = PlanarTrackSeedResolver.resolve(
            frameIndex = 15,
            frameBoundaries = emptyMap(),
            keyframes = listOf(first, last),
            minimumPointCount = 4
        )

        assertEquals(listOf(
            PlanarPoint(10.0, 5.0), PlanarPoint(110.0, 5.0),
            PlanarPoint(110.0, 105.0), PlanarPoint(10.0, 105.0)
        ), seed)
    }

    @Test
    fun planarSeedRejectsMalformedCoordinatePayloads() {
        val malformed = EditorKeyframe(
            id = "bad-planar", frameIndex = 15, targetId = "planar-surface",
            targetType = "PLANAR_SURFACE", values = listOf(1f, 2f, 3f), source = "MANUAL"
        )

        val seed = PlanarTrackSeedResolver.resolve(
            frameIndex = 15,
            frameBoundaries = emptyMap(),
            keyframes = listOf(malformed),
            minimumPointCount = 3
        )

        assertEquals(null, seed)
    }


}
