package com.trackstudio.app.tracking

import androidx.test.ext.junit.runners.AndroidJUnit4
import com.trackstudio.app.motion.model.MotionPoint
import com.trackstudio.app.motion.model.MotionSearchMode
import com.trackstudio.app.motion.model.MotionTrackStatus
import com.trackstudio.app.motion.opencv.OpenCvMotionTrackingEngine
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

@RunWith(AndroidJUnit4::class)
class MotionTrackingEngineInstrumentationTest {
    @Test
    fun doesNotReacquireAnUnrelatedTextureInEitherEngineMode() {
        assertTrue("OpenCV runtime is unavailable", OpenCvRuntime.ensureLoaded())
        for (useColmapRecovery in listOf(false, true)) {
            val first = Mat(180, 240, CvType.CV_8UC1)
            val unrelated = Mat(180, 240, CvType.CV_8UC1)
            val engine = OpenCvMotionTrackingEngine(useColmapRecovery = useColmapRecovery)
            try {
                Core.setRNGSeed(101)
                Core.randu(first, 0.0, 255.0)
                Core.setRNGSeed(909)
                Core.randu(unrelated, 0.0, 255.0)

                engine.initialize(first, listOf(MotionPoint("target", 100f, 80f)), 0)
                val result = engine.trackNext(unrelated, 1)
                val observation = result.observations.single()

                assertEquals("COLMAP recovery=$useColmapRecovery", MotionTrackStatus.LOST, observation.status)
                assertEquals(100f, observation.x, 0.01f)
                assertEquals(80f, observation.y, 0.01f)
                assertEquals(0f, observation.confidence, 0f)
            } finally {
                engine.close()
                first.release()
                unrelated.release()
            }
        }
    }

    @Test
    fun circleSearchTracksTheCentreUsingConsensusFromSurroundingFeatures() {
        assertTrue("OpenCV runtime is unavailable", OpenCvRuntime.ensureLoaded())
        val first = Mat(180, 240, CvType.CV_8UC1)
        val second = Mat()
        val transform = Mat(2, 3, CvType.CV_32F)
        val engine = OpenCvMotionTrackingEngine(useColmapRecovery = false)
        try {
            Core.setRNGSeed(821)
            Core.randu(first, 0.0, 255.0)
            transform.put(0, 0, 1.0, 0.0, 4.0, 0.0, 1.0, 3.0)
            Imgproc.warpAffine(first, second, transform, Size(240.0, 180.0))

            engine.initialize(
                first,
                listOf(MotionPoint("circle-target", 100f, 80f, 32f, MotionSearchMode.CIRCLE)),
                0
            )
            val observation = engine.trackNext(second, 1).observations.single()

            assertEquals(MotionTrackStatus.TRACKED, observation.status)
            assertEquals(104f, observation.x, 1.5f)
            assertEquals(83f, observation.y, 1.5f)
            assertTrue(observation.confidence > 0f)
        } finally {
            engine.close()
            first.release()
            second.release()
            transform.release()
        }
    }

    @Test
    fun colmapSiftRecoveryHandlesMultipleSelectedPoints() {
        assertTrue("OpenCV runtime is unavailable", OpenCvRuntime.ensureLoaded())
        val first = Mat(180, 240, CvType.CV_8UC1)
        val second = Mat()
        val transform = Mat(2, 3, CvType.CV_32F)
        val engine = OpenCvMotionTrackingEngine(useColmapRecovery = true)
        try {
            Core.setRNGSeed(731)
            Core.randu(first, 0.0, 255.0)
            transform.put(0, 0, 1.0, 0.0, 4.0, 0.0, 1.0, 3.0)
            Imgproc.warpAffine(first, second, transform, Size(240.0, 180.0))

            engine.initialize(
                first,
                listOf(
                    MotionPoint("left-target", 72f, 72f),
                    MotionPoint("right-target", 168f, 108f)
                ),
                0
            )
            // Frame 5 forces the periodic SIFT-assisted verification path.
            val observations = engine.trackNext(second, 5).observations

            assertEquals(2, observations.size)
            assertTrue(observations.all { it.status == MotionTrackStatus.TRACKED })
            assertEquals(76f, observations.first { it.pointId == "left-target" }.x, 1.5f)
            assertEquals(172f, observations.first { it.pointId == "right-target" }.x, 1.5f)
        } finally {
            engine.close()
            first.release()
            second.release()
            transform.release()
        }
    }

    @Test
    fun planarColmapSiftTracksASelectedSurfaceWithMultipleVertices() {
        assertTrue("OpenCV runtime is unavailable", OpenCvRuntime.ensureLoaded())
        val first = Mat(240, 320, CvType.CV_8UC1)
        val second = Mat()
        val transform = Mat(2, 3, CvType.CV_32F)
        val engine = PlanarTrackingEngine(PlanarTrackingMode.OPENCV_COLMAP_SIFT, maximumFeatures = 600)
        val surface = PlanarSurface(
            listOf(
                PlanarPoint(58.0, 46.0),
                PlanarPoint(250.0, 54.0),
                PlanarPoint(238.0, 190.0),
                PlanarPoint(72.0, 182.0)
            )
        )
        try {
            Core.setRNGSeed(1931)
            Core.randu(first, 0.0, 255.0)
            transform.put(0, 0, 1.0, 0.0, 3.0, 0.0, 1.0, 2.0)
            Imgproc.warpAffine(first, second, transform, Size(320.0, 240.0))

            engine.initialize(first, surface, 0)
            val result = engine.trackNext(second, 1)

            assertTrue("Planar COLMAP SIFT should track the selected polygon", result.tracked)
            assertEquals(4, result.boundary.size)
            assertEquals(61.0, result.boundary[0].x, 3.0)
            assertEquals(48.0, result.boundary[0].y, 3.0)
        } finally {
            engine.close()
            first.release()
            second.release()
            transform.release()
        }
    }

    @Test
    fun planarOpenCvTracksSelectedSurfaceWithOpticalFlow() {
        assertTrue("OpenCV runtime is unavailable", OpenCvRuntime.ensureLoaded())
        val first = Mat(240, 320, CvType.CV_8UC1)
        val second = Mat()
        val transform = Mat(2, 3, CvType.CV_32F)
        val engine = PlanarTrackingEngine(PlanarTrackingMode.OPENCV, maximumFeatures = 600)
        val surface = PlanarSurface(
            listOf(
                PlanarPoint(58.0, 46.0),
                PlanarPoint(250.0, 54.0),
                PlanarPoint(238.0, 190.0),
                PlanarPoint(72.0, 182.0)
            )
        )
        try {
            Core.setRNGSeed(1932)
            Core.randu(first, 0.0, 255.0)
            transform.put(0, 0, 1.0, 0.0, 3.0, 0.0, 1.0, 2.0)
            Imgproc.warpAffine(first, second, transform, Size(320.0, 240.0))

            engine.initialize(first, surface, 0)
            val result = engine.trackNext(second, 1)

            assertTrue("Planar OpenCV should track the selected polygon", result.tracked)
            assertEquals(4, result.boundary.size)
            assertEquals(61.0, result.boundary[0].x, 3.0)
            assertEquals(48.0, result.boundary[0].y, 3.0)
        } finally {
            engine.close()
            first.release()
            second.release()
            transform.release()
        }
    }

    @Test
    fun tracksTranslatedTexturedPointWithForwardBackwardValidation() {
        assertTrue("OpenCV runtime is unavailable", OpenCvRuntime.ensureLoaded())
        val first = Mat(180, 240, CvType.CV_8UC1)
        val second = Mat()
        val transform = Mat(2, 3, CvType.CV_32F)
        val engine = OpenCvMotionTrackingEngine(useColmapRecovery = false)
        try {
            Core.setRNGSeed(417)
            Core.randu(first, 0.0, 255.0)
            transform.put(0, 0, 1.0, 0.0, 4.0, 0.0, 1.0, 3.0)
            Imgproc.warpAffine(first, second, transform, Size(240.0, 180.0))

            engine.initialize(first, listOf(MotionPoint("test-point", 100f, 80f)), 0)
            val result = engine.trackNext(second, 1)
            val observation = result.observations.single()

            assertEquals(MotionTrackStatus.TRACKED, observation.status)
            assertEquals(104f, observation.x, 1.5f)
            assertEquals(83f, observation.y, 1.5f)
            assertTrue(observation.confidence > 0f)
        } finally {
            engine.close()
            first.release()
            second.release()
            transform.release()
        }
    }
}
