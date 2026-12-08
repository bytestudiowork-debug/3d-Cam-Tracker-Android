package com.trackstudio.app.playback

import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class PlaybackControllerTest {
    private class RecordingFrameSource : FrameSource {
        val requestedFrames = mutableListOf<Int>()
        override fun requestFrame(index: Int) { requestedFrames += index }
        override suspend fun presentFrame(index: Int) = Unit
        override fun prefetchForward(fromIndex: Int) = Unit
    }

    @Test
    fun synchronizeFrameUpdatesPlayheadWithoutRequestingAnotherFrame() {
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        val source = RecordingFrameSource()
        val controller = PlaybackController(scope, source) {}

        try {
            controller.configure(
                frameCount = 100,
                fps = 30.0,
                currentFrame = 5,
                rangeStartFrame = 0,
                rangeEndFrame = 99
            )

            controller.synchronizeFrame(42)

            assertTrue(source.requestedFrames.isEmpty())
            controller.nextFrame()
            assertEquals(listOf(43), source.requestedFrames)
        } finally {
            controller.release()
            scope.cancel()
        }
    }

    @Test
    fun synchronizeFrameRespectsPlaybackRange() {
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        val source = RecordingFrameSource()
        val controller = PlaybackController(scope, source) {}

        try {
            controller.configure(
                frameCount = 100,
                fps = 30.0,
                currentFrame = 20,
                rangeStartFrame = 10,
                rangeEndFrame = 50
            )

            controller.synchronizeFrame(90)
            controller.nextFrame()

            assertEquals(listOf(50), source.requestedFrames)
        } finally {
            controller.release()
            scope.cancel()
        }
    }
}
