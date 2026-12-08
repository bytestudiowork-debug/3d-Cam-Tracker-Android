package com.trackstudio.app.playback

import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlin.math.ceil

interface FrameSource {
    fun requestFrame(index: Int)
    suspend fun presentFrame(index: Int)
    fun prefetchForward(fromIndex: Int)
}

/**
 * Real-time playback clock over an image sequence.
 *
 * Timing uses a monotonic clock and the selected playback speed.
 * Frames are presented before the playhead advances, so slow decoding
 * cannot create a burst of frames or a permanently fast clock.
 */
class PlaybackController(
    private val scope: CoroutineScope,
    private val source: FrameSource,
    private val onPlayingChanged: (Boolean) -> Unit
) {
    private var playbackJob: Job? = null
    private var frameCount = 0
    private var fps = 24.0
    private var speed = 1.0
    private var currentFrame = 0
    private var rangeStartFrame = 0
    private var rangeEndFrame = -1

    val isPlaying: Boolean
        get() = playbackJob?.isActive == true

    val playbackSpeed: Double
        get() = speed

    fun configure(
        frameCount: Int,
        fps: Double,
        currentFrame: Int = 0,
        speed: Double = 1.0,
        rangeStartFrame: Int = 0,
        rangeEndFrame: Int = frameCount - 1
    ) {
        stop()
        this.frameCount = frameCount.coerceAtLeast(0)
        this.fps = fps.coerceIn(1.0, 240.0)
        this.speed = speed.coerceIn(0.25, 2.0)
        this.rangeStartFrame = if (this.frameCount > 0) rangeStartFrame.coerceIn(0, this.frameCount - 1) else 0
        this.rangeEndFrame = if (this.frameCount > 0) rangeEndFrame.coerceIn(this.rangeStartFrame, this.frameCount - 1) else -1
        this.currentFrame =
            if (this.frameCount > 0) currentFrame.coerceIn(this.rangeStartFrame, this.rangeEndFrame) else 0
    }

    fun setRange(startFrame: Int, endFrame: Int) {
        if (frameCount <= 0) return
        stop()
        rangeStartFrame = startFrame.coerceIn(0, frameCount - 1)
        rangeEndFrame = endFrame.coerceIn(rangeStartFrame, frameCount - 1)
        if (currentFrame !in rangeStartFrame..rangeEndFrame) {
            currentFrame = currentFrame.coerceIn(rangeStartFrame, rangeEndFrame)
            source.requestFrame(currentFrame)
        }
    }

    fun setSpeed(value: Double) {
        speed = value.coerceIn(0.25, 2.0)
    }

    fun play() {
        if (frameCount <= 0 || isPlaying) return

        if (currentFrame >= rangeEndFrame) {
            currentFrame = rangeStartFrame
            source.requestFrame(rangeStartFrame)
        }

        onPlayingChanged(true)

        playbackJob = scope.launch {
            var nextFrameDeadline = System.nanoTime() + frameIntervalNanos()

            while (isActive && currentFrame < rangeEndFrame) {
                source.prefetchForward(currentFrame)
                waitUntil(nextFrameDeadline)

                if (!isActive || currentFrame >= rangeEndFrame) break

                val target = currentFrame + 1
                source.presentFrame(target)
                currentFrame = target

                val interval = frameIntervalNanos()
                nextFrameDeadline += interval

                val now = System.nanoTime()
                if (nextFrameDeadline <= now) {
                    nextFrameDeadline = now + interval
                }
            }

            if (isActive) {
                playbackJob = null
                onPlayingChanged(false)
            }
        }
    }

    fun pause() = stop()

    private fun stop() {
        val wasPlaying = isPlaying
        playbackJob?.cancel()
        playbackJob = null
        if (wasPlaying) onPlayingChanged(false)
    }

    fun nextFrame() = jumpTo(currentFrame + 1)
    fun previousFrame() = jumpTo(currentFrame - 1)
    fun firstFrame() = jumpTo(rangeStartFrame)
    fun lastFrame() = jumpTo(rangeEndFrame)
    fun seekTo(frame: Int) = jumpTo(frame)

    /**
     * Synchronize the playhead after an external sequential process (such as tracking)
     * has already presented frames itself. Unlike seekTo, this does not request/decode
     * the frame again; it only keeps the next Play action anchored to the visible frame.
     */
    fun synchronizeFrame(frame: Int) {
        if (frameCount <= 0) return
        currentFrame = frame.coerceIn(rangeStartFrame, rangeEndFrame)
    }

    private fun jumpTo(frame: Int) {
        stop()
        if (frameCount <= 0) return
        currentFrame = frame.coerceIn(rangeStartFrame, rangeEndFrame)
        source.requestFrame(currentFrame)
    }

    fun release() = stop()

    private suspend fun waitUntil(deadlineNanos: Long) {
        while (true) {
            val remainingNanos = deadlineNanos - System.nanoTime()
            if (remainingNanos <= 0L) return

            val millis = ceil(remainingNanos / 1_000_000.0)
                .toLong()
                .coerceAtLeast(1L)
            delay(millis)
        }
    }

    private fun frameIntervalNanos(): Long =
        (1_000_000_000.0 / (fps * speed)).toLong().coerceAtLeast(1L)
}
