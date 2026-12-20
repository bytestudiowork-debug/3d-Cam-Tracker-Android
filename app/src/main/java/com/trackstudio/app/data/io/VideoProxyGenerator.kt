package com.trackstudio.app.data.io

import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.yield
import java.io.File
import java.io.FileOutputStream

/**
 * Builds the editor cache from a single sequential MediaCodec decode.
 *
 * Using one decoder avoids repeatedly seeking the source video for every
 * timestamp (which can decode the same GOP many times). The source video stays
 * the project media; these JPEGs are an internal preview cache only.
 */
class VideoProxyGenerator(private val context: Context) {
    fun generate(
        uri: Uri, frameCount: Int, rotationDegrees: Int, scale: Float,
        jpegQuality: Int, outputDir: File
    ): Flow<ProxyProgress> = generateInternal(
        uri, frameCount, rotationDegrees, scale, scale, jpegQuality, outputDir, null
    )

    fun generateDual(
        uri: Uri, frameCount: Int, rotationDegrees: Int,
        viewerScale: Float, trackingScale: Float, jpegQuality: Int,
        viewerOutputDir: File, trackingOutputDir: File
    ): Flow<ProxyProgress> = generateInternal(
        uri, frameCount, rotationDegrees, viewerScale, trackingScale,
        jpegQuality, viewerOutputDir, trackingOutputDir
    )

    private fun generateInternal(
        uri: Uri, frameCount: Int, rotationDegrees: Int,
        requestedViewerScale: Float, requestedTrackingScale: Float,
        jpegQuality: Int, viewerOutputDir: File, trackingOutputDir: File?
    ): Flow<ProxyProgress> = flow {
        var decoder: SequentialVideoFrameDecoder? = null
        try {
            require(frameCount > 0) { "The video does not contain any frames." }
            prepareDirectory(viewerOutputDir)
            trackingOutputDir?.let(::prepareDirectory)

            val viewerScale = requestedViewerScale.coerceIn(0.125f, 1f)
            val trackingScale = requestedTrackingScale.coerceIn(0.125f, viewerScale)
            val viewerQuality = jpegQuality.coerceIn(40, 100)
            val trackingQuality = maxOf(viewerQuality, 90)
            decoder = SequentialVideoFrameDecoder(
                context = context,
                uri = uri,
                rotationDegrees = rotationDegrees,
                outputScale = viewerScale
            )

            for (index in 0 until frameCount) {
                emit(ProxyProgress.Generating(index, frameCount))
                val viewerFrame = decoder.nextFrame()
                    ?: error("The video ended before frame ${index + 1} could be decoded.")
                try {
                    writeJpeg(viewerFrame, File(viewerOutputDir, frameName(index)), viewerQuality)
                    if (trackingOutputDir != null) {
                        val trackingWidth = (viewerFrame.width * trackingScale / viewerScale)
                            .toInt().coerceAtLeast(1)
                        val trackingHeight = (viewerFrame.height * trackingScale / viewerScale)
                            .toInt().coerceAtLeast(1)
                        val trackingFrame = if (
                            viewerFrame.width != trackingWidth || viewerFrame.height != trackingHeight
                        ) Bitmap.createScaledBitmap(viewerFrame, trackingWidth, trackingHeight, true)
                        else viewerFrame
                        try {
                            writeJpeg(
                                trackingFrame,
                                File(trackingOutputDir, frameName(index)),
                                trackingQuality
                            )
                        } finally {
                            if (trackingFrame !== viewerFrame) trackingFrame.recycle()
                        }
                    }
                } finally {
                    viewerFrame.recycle()
                }
                yield()
            }
            emit(ProxyProgress.Done(viewerOutputDir))
        } catch (cancelled: CancellationException) {
            clearProxyFrames(viewerOutputDir)
            trackingOutputDir?.let(::clearProxyFrames)
            throw cancelled
        } catch (error: Exception) {
            clearProxyFrames(viewerOutputDir)
            trackingOutputDir?.let(::clearProxyFrames)
            emit(ProxyProgress.Failed(error.message ?: "Video proxy generation failed."))
        } finally {
            runCatching { decoder?.close() }
        }
    }.flowOn(Dispatchers.IO)

    private fun prepareDirectory(directory: File) {
        if (!directory.exists()) check(directory.mkdirs()) { "Could not create proxy directory." }
        clearProxyFrames(directory)
    }

    private fun clearProxyFrames(directory: File) {
        directory.listFiles()
            ?.filter { it.isFile && it.name.startsWith("proxy_") && it.name.endsWith(".jpg") }
            ?.forEach { it.delete() }
    }

    private fun writeJpeg(bitmap: Bitmap, destination: File, quality: Int) {
        val written = FileOutputStream(destination).use {
            bitmap.compress(Bitmap.CompressFormat.JPEG, quality, it)
        }
        check(written) { "Could not write proxy frame: ${destination.name}." }
    }

    private fun frameName(index: Int) = "proxy_%05d.jpg".format(index)
}
