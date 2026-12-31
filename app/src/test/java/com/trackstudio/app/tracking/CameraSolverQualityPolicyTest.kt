package com.trackstudio.app.tracking

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.opencv.core.Point3

class CameraSolverQualityPolicyTest {
    @Test
    fun longClipsReduceFeatureBudgetAndBoundTrackHistory() {
        assertEquals(
            650,
            CameraSolverResourcePolicy.featureBudget(
                requestedFeatures = 1_200,
                frameCount = 500,
                maxHeapBytes = 256L * 1024L * 1024L
            )
        )
        assertEquals(2_600, CameraSolverResourcePolicy.maxRetainedTracks(650))
        assertEquals(
            900,
            CameraSolverResourcePolicy.featureBudget(
                requestedFeatures = 900,
                frameCount = 40,
                maxHeapBytes = 512L * 1024L * 1024L
            )
        )
    }

    @Test
    fun focalRefinementRequiresMultiViewSupportAndTranslationBaseline() {
        val poses = listOf(
            pose(0, 0.0),
            pose(1, 0.2),
            pose(2, 0.4),
            pose(3, 0.6)
        )
        val landmarks = (0 until 60).map { index ->
            CameraLandmark(
                trackId = index,
                position = Point3((index % 10) * 0.1, (index / 10) * 0.1, 5.0),
                observationCount = 4,
                meanReprojectionErrorPx = 0.5
            )
        }
        val tracks = (0 until 60).map { index ->
            CameraFeatureTrack(
                id = index,
                observations = (0 until 4).map { frame ->
                    CameraFeatureObservation(frame, index.toDouble(), frame.toDouble(), index)
                }
            )
        }

        assertTrue(
            FocalLengthRefinementPolicy.isObservable(
                poses, landmarks, tracks, imageWidth = 640, imageHeight = 480
            )
        )
        assertFalse(
            FocalLengthRefinementPolicy.isObservable(
                poses.map { pose(it.frameIndex, 0.0) },
                landmarks,
                tracks,
                imageWidth = 640,
                imageHeight = 480
            )
        )
    }

    @Test
    fun focalRefinementRejectsUnboundedOrInconsistentIntrinsics() {
        val initial = CameraIntrinsics(600.0, 0.0, 320.0, 600.0, 240.0)
        assertTrue(
            FocalLengthRefinementPolicy.isPlausible(
                initial, CameraIntrinsics(660.0, 0.0, 320.0, 600.0 * 1.1, 240.0)
            )
        )
        assertFalse(
            FocalLengthRefinementPolicy.isPlausible(
                initial, CameraIntrinsics(1_200.0, 0.0, 320.0, 600.0, 240.0)
            )
        )
        assertFalse(
            FocalLengthRefinementPolicy.isPlausible(
                initial, CameraIntrinsics(660.0, 0.0, 320.0, 900.0, 240.0)
            )
        )
    }

    private fun pose(frame: Int, centerX: Double) = CameraPose(
        frameIndex = frame,
        rotation = doubleArrayOf(
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0
        ),
        translation = doubleArrayOf(-centerX, 0.0, 0.0),
        status = if (frame == 0) CameraPoseStatus.REFERENCE else CameraPoseStatus.PNP_REGISTERED
    )
}
