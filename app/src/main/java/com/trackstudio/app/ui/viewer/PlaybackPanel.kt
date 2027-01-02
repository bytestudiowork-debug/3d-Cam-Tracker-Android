package com.trackstudio.app.ui.viewer

import android.widget.Toast
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.Pause
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.SkipNext
import androidx.compose.material.icons.filled.SkipPrevious
import androidx.compose.material.icons.outlined.KeyboardArrowLeft
import androidx.compose.material.icons.outlined.KeyboardArrowRight
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.trackstudio.app.ui.theme.AccentPrimary
import com.trackstudio.app.ui.theme.PanelBorder
import com.trackstudio.app.ui.theme.PanelSurfaceRaised
import com.trackstudio.app.ui.theme.TextDisabled
import com.trackstudio.app.ui.theme.TextPrimary
import com.trackstudio.app.ui.theme.TextSecondary
import com.trackstudio.app.ui.theme.ViewerBackground
import com.trackstudio.app.viewmodel.ViewerUiState
import java.util.Locale
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.roundToInt

private val PlayheadColor = Color(0xFFFF4D4F)
private val TransportButtonBackground = Color(0xFF111A2B)
private val TransportButtonBorder = Color(0xFF1E2A42)
private val StripPlaceholder = Color(0xFF121C2E)
private val FrameWidth = 26.dp
private val StripHeight = 38.dp

/**
 * Transport row plus the scrolling filmstrip timeline.
 *
 * The strip is the real footage: one thumbnail per frame, decoded lazily by
 * [FilmstripThumbnails]. Tapping it opens trim mode, dragging a handle trims,
 * dragging anywhere else scrolls the strip, and the plus button at the right
 * end is the (not yet wired) add-media entry point.
 */
@Composable
fun PlaybackPanel(
    state: ViewerUiState,
    thumbnails: FilmstripThumbnails?,
    compact: Boolean,
    panelHeight: Dp,
    trimMode: Boolean,
    onTrimModeChanged: (Boolean) -> Unit,
    onPlayPause: () -> Unit,
    onFirstFrame: () -> Unit,
    onLastFrame: () -> Unit,
    onPreviousFrame: () -> Unit,
    onNextFrame: () -> Unit,
    onSeek: (Int) -> Unit,
    onSpeedChanged: (Double) -> Unit,
    onTrimStartChanged: (Int) -> Unit,
    onTrimEndChanged: (Int) -> Unit,
    onResetTrim: () -> Unit,
    modifier: Modifier = Modifier
) {
    val compactLayout = compact || LocalConfiguration.current.screenWidthDp < 430
    val context = LocalContext.current
    val playback = state.playback
    val hasFrames = playback.frameCount > 0
    val lastFrame = (playback.frameCount - 1).coerceAtLeast(0)
    val keyframeFrames = remember(state.editorKeyframes) {
        state.editorKeyframes.map { it.frameIndex }.distinct().sorted()
    }

    Column(
        modifier = modifier
            .fillMaxWidth()
            .height(panelHeight)
            .padding(
                horizontal = if (compactLayout) 8.dp else 10.dp,
                vertical = 2.dp
            )
    ) {
        PlaybackHeader(
            currentFrame = playback.currentFrame,
            frameCount = playback.frameCount,
            fps = playback.fps,
            isPlaying = playback.isPlaying,
            compact = compactLayout,
            onPlayPause = onPlayPause,
            onFirstFrame = onFirstFrame,
            onLastFrame = onLastFrame,
            onPreviousFrame = onPreviousFrame,
            onNextFrame = onNextFrame
        )

        if (hasFrames) {
            FilmstripTimeline(
                frameCount = playback.frameCount,
                currentFrame = playback.currentFrame,
                fps = playback.fps,
                thumbnails = thumbnails,
                trimStartFrame = playback.trimStartFrame,
                trimEndFrame = if (playback.trimEndFrame >= 0) playback.trimEndFrame else lastFrame,
                trimMode = trimMode,
                keyframeFrames = keyframeFrames,
                compact = compactLayout,
                onSeek = onSeek,
                onEnterTrimMode = { onTrimModeChanged(true) },
                onExitTrimMode = { onTrimModeChanged(false) },
                onTrimStartChanged = onTrimStartChanged,
                onTrimEndChanged = onTrimEndChanged,
                onResetTrim = onResetTrim,
                onAddMedia = {
                    Toast.makeText(context, "Adding media comes in a later update.", Toast.LENGTH_SHORT).show()
                }
            )
        }
    }
}

@Composable
private fun PlaybackHeader(
    currentFrame: Int,
    frameCount: Int,
    fps: Double,
    isPlaying: Boolean,
    compact: Boolean,
    onPlayPause: () -> Unit,
    onFirstFrame: () -> Unit,
    onLastFrame: () -> Unit,
    onPreviousFrame: () -> Unit,
    onNextFrame: () -> Unit
) {
    val hasFrames = frameCount > 0
    val lastFrame = (frameCount - 1).coerceAtLeast(0)
    val buttonSize = if (compact) 32.dp else 36.dp

    Row(
        modifier = Modifier
            .fillMaxWidth()
            .height(if (compact) 42.dp else 48.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        TransportButton(
            icon = Icons.Outlined.KeyboardArrowLeft,
            description = "Previous frame",
            enabled = hasFrames && currentFrame > 0,
            size = buttonSize,
            onClick = onPreviousFrame
        )
        Spacer(Modifier.width(6.dp))
        TransportButton(
            icon = Icons.Filled.SkipPrevious,
            description = "First frame",
            enabled = hasFrames && currentFrame > 0,
            size = buttonSize,
            onClick = onFirstFrame
        )
        Spacer(Modifier.width(6.dp))
        PlayButton(
            isPlaying = isPlaying,
            enabled = hasFrames,
            size = if (compact) 40.dp else 44.dp,
            onClick = onPlayPause
        )
        Spacer(Modifier.width(6.dp))
        TransportButton(
            icon = Icons.Filled.SkipNext,
            description = "Last frame",
            enabled = hasFrames && currentFrame < lastFrame,
            size = buttonSize,
            onClick = onLastFrame
        )
        Spacer(Modifier.width(6.dp))
        TransportButton(
            icon = Icons.Outlined.KeyboardArrowRight,
            description = "Next frame",
            enabled = hasFrames && currentFrame < lastFrame,
            size = buttonSize,
            onClick = onNextFrame
        )

        Spacer(Modifier.weight(1f))

        Column(horizontalAlignment = Alignment.End) {
            Text(
                text = frameTimecode(currentFrame, fps),
                color = TextPrimary,
                fontFamily = FontFamily.Monospace,
                fontWeight = FontWeight.Bold,
                fontSize = if (compact) 13.sp else 15.sp
            )
            Text(
                text = "FRAME ${(currentFrame + 1).coerceAtLeast(0)} / $frameCount",
                color = TextSecondary,
                fontSize = if (compact) 8.sp else 9.sp
            )
        }
    }
}

@Composable
private fun TransportButton(
    icon: ImageVector,
    description: String,
    enabled: Boolean,
    size: Dp,
    onClick: () -> Unit
) {
    Box(
        modifier = Modifier
            .size(size)
            .clip(CircleShape)
            .background(TransportButtonBackground)
            .border(1.dp, TransportButtonBorder, CircleShape)
            .clickable(enabled = enabled, onClick = onClick),
        contentAlignment = Alignment.Center
    ) {
        Icon(
            imageVector = icon,
            contentDescription = description,
            tint = if (enabled) TextPrimary else TextDisabled,
            modifier = Modifier.size(size * 0.5f)
        )
    }
}

@Composable
private fun PlayButton(
    isPlaying: Boolean,
    enabled: Boolean,
    size: Dp,
    onClick: () -> Unit
) {
    Box(
        modifier = Modifier
            .size(size)
            .clip(CircleShape)
            .background(if (enabled) AccentPrimary else PanelSurfaceRaised)
            .clickable(enabled = enabled, onClick = onClick),
        contentAlignment = Alignment.Center
    ) {
        Icon(
            imageVector = if (isPlaying) Icons.Filled.Pause else Icons.Filled.PlayArrow,
            contentDescription = if (isPlaying) "Pause" else "Play",
            tint = Color.White,
            modifier = Modifier.size(size * 0.52f)
        )
    }
}

@Composable
private fun FilmstripTimeline(
    frameCount: Int,
    currentFrame: Int,
    fps: Double,
    thumbnails: FilmstripThumbnails?,
    trimStartFrame: Int,
    trimEndFrame: Int,
    trimMode: Boolean,
    keyframeFrames: List<Int>,
    compact: Boolean,
    onSeek: (Int) -> Unit,
    onEnterTrimMode: () -> Unit,
    onExitTrimMode: () -> Unit,
    onTrimStartChanged: (Int) -> Unit,
    onTrimEndChanged: (Int) -> Unit,
    onResetTrim: () -> Unit,
    onAddMedia: () -> Unit
) {
    if (frameCount <= 0) return
    val lastFrame = (frameCount - 1).coerceAtLeast(0)
    val trimStart = trimStartFrame.coerceIn(0, lastFrame)
    val trimEnd = trimEndFrame.coerceIn(trimStart, lastFrame)
    val isTrimmed = trimStart > 0 || trimEnd < lastFrame
    val latestTrimStart by rememberUpdatedState(trimStart)
    val latestTrimEnd by rememberUpdatedState(trimEnd)
    val density = LocalDensity.current
    val frameWidthPx = with(density) { FrameWidth.toPx() }
    val handleTouchPx = with(density) { 26.dp.toPx() }

    Column(Modifier.fillMaxWidth()) {
        Row(
            modifier = Modifier.fillMaxWidth().padding(bottom = 2.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Box(
                Modifier
                    .size(6.dp)
                    .clip(CircleShape)
                    .background(if (trimMode) AccentPrimary else TextSecondary)
            )
            Spacer(Modifier.width(6.dp))
            Text(
                text = if (trimMode) "TRIM" else "TIMELINE",
                color = TextSecondary,
                fontSize = 9.sp,
                fontWeight = FontWeight.SemiBold
            )
            Spacer(Modifier.weight(1f))
            if (trimMode) {
                Text(
                    text = "RESET",
                    color = if (isTrimmed) AccentPrimary else TextDisabled,
                    fontSize = 9.sp,
                    fontWeight = FontWeight.SemiBold,
                    modifier = Modifier
                        .clickable(enabled = isTrimmed, onClick = onResetTrim)
                        .padding(horizontal = 6.dp, vertical = 2.dp)
                )
                Text(
                    text = "DONE",
                    color = AccentPrimary,
                    fontSize = 9.sp,
                    fontWeight = FontWeight.SemiBold,
                    modifier = Modifier
                        .clickable(onClick = onExitTrimMode)
                        .padding(start = 2.dp, end = 2.dp, top = 2.dp, bottom = 2.dp)
                )
            } else {
                Text(
                    text = if (keyframeFrames.isEmpty()) "$frameCount FRAMES" else "${keyframeFrames.size} KEYFRAMES",
                    color = TextSecondary,
                    fontSize = 9.sp
                )
            }
        }

        if (trimMode) {
            Text(
                text = "IN " + frameTimecode(trimStart, fps) + "   OUT " + frameTimecode(trimEnd, fps),
                color = AccentPrimary,
                fontFamily = FontFamily.Monospace,
                fontSize = 8.sp,
                modifier = Modifier.padding(bottom = 2.dp)
            )
        }

        BoxWithConstraints(
            modifier = Modifier
                .fillMaxWidth()
                .height(StripHeight)
        ) {
            val widthPx = constraints.maxWidth.toFloat()
            val cellWidth = if (widthPx > 0f) {
                maxOf(frameWidthPx, widthPx / frameCount.toFloat())
            } else {
                frameWidthPx
            }
            val contentWidth = cellWidth * frameCount
            val maxScroll = (contentWidth - widthPx).coerceAtLeast(0f)
            var scrollPx by remember { mutableFloatStateOf(0f) }
            var draggingHandle by remember { mutableIntStateOf(0) }
            val windowKey by remember(cellWidth) {
                derivedStateOf { ((scrollPx / cellWidth).toInt() / 6) * 6 }
            }

            fun frameAt(x: Float): Int =
                ((x + scrollPx) / cellWidth).toInt().coerceIn(0, lastFrame)

            fun handleAt(x: Float): Int {
                val leftX = latestTrimStart * cellWidth - scrollPx
                val rightX = (latestTrimEnd + 1) * cellWidth - scrollPx
                val leftHit = abs(x - leftX) <= handleTouchPx
                val rightHit = abs(x - rightX) <= handleTouchPx
                return when {
                    leftHit && rightHit -> if (abs(x - leftX) <= abs(x - rightX)) 1 else 2
                    leftHit -> 1
                    rightHit -> 2
                    else -> 0
                }
            }

            LaunchedEffect(windowKey, widthPx, cellWidth, frameCount, thumbnails) {
                val provider = thumbnails ?: return@LaunchedEffect
                if (widthPx <= 0f) return@LaunchedEffect
                val first = (scrollPx / cellWidth).toInt() - 2
                val span = ceil(widthPx / cellWidth).toInt() + 4
                provider.ensureWindow(first, first + span)
            }

            LaunchedEffect(currentFrame, widthPx, cellWidth, frameCount) {
                if (widthPx <= 0f || maxScroll <= 0f) return@LaunchedEffect
                val playheadX = currentFrame * cellWidth - scrollPx
                if (playheadX < 0f || playheadX > widthPx - cellWidth) {
                    scrollPx = (currentFrame * cellWidth - widthPx / 2f).coerceIn(0f, maxScroll)
                }
            }

            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .clip(RoundedCornerShape(8.dp))
                    .background(ViewerBackground)
                    .border(1.dp, PanelBorder, RoundedCornerShape(8.dp))
                    .pointerInput(trimMode, cellWidth, widthPx) {
                        detectTapGestures { position ->
                            onSeek(frameAt(position.x))
                            if (!trimMode) onEnterTrimMode()
                        }
                    }
                    .pointerInput(trimMode, cellWidth, widthPx, maxScroll) {
                        detectDragGestures(
                            onDragStart = { position ->
                                draggingHandle = if (trimMode) handleAt(position.x) else 0
                            },
                            onDragEnd = { draggingHandle = 0 },
                            onDragCancel = { draggingHandle = 0 },
                            onDrag = { change, amount ->
                                change.consume()
                                when (draggingHandle) {
                                    1 -> onTrimStartChanged(
                                        frameAt(change.position.x)
                                            .coerceAtMost(latestTrimEnd - 1)
                                            .coerceAtLeast(0)
                                    )
                                    2 -> onTrimEndChanged(
                                        frameAt(change.position.x)
                                            .coerceAtLeast(latestTrimStart + 1)
                                            .coerceAtMost(lastFrame)
                                    )
                                    else -> scrollPx = (scrollPx - amount.x).coerceIn(0f, maxScroll)
                                }
                            }
                        )
                    }
            ) {
                Canvas(Modifier.fillMaxSize()) {
                    val stripHeight = size.height
                    val firstVisible = (scrollPx / cellWidth).toInt().coerceIn(0, lastFrame)
                    val lastVisible = ceil((scrollPx + size.width) / cellWidth).toInt().coerceIn(0, lastFrame)
                    for (index in firstVisible..lastVisible) {
                        val left = index * cellWidth - scrollPx
                        val image = thumbnails?.imageAt(index)
                        if (image != null) {
                            drawImage(
                                image = image,
                                srcOffset = IntOffset.Zero,
                                srcSize = IntSize(image.width, image.height),
                                dstOffset = IntOffset(left.roundToInt(), 0),
                                dstSize = IntSize(ceil(cellWidth).toInt(), stripHeight.toInt()),
                                filterQuality = FilterQuality.Low
                            )
                        } else {
                            drawRect(
                                color = StripPlaceholder,
                                topLeft = Offset(left, 0f),
                                size = Size(cellWidth + 1f, stripHeight)
                            )
                        }
                    }

                    val leftTrimX = trimStart * cellWidth - scrollPx
                    val rightTrimX = (trimEnd + 1) * cellWidth - scrollPx
                    if (trimMode) {
                        val shade = Color.Black.copy(alpha = 0.6f)
                        if (leftTrimX > 0f) {
                            drawRect(shade, Offset.Zero, Size(leftTrimX, stripHeight))
                        }
                        if (rightTrimX < size.width) {
                            drawRect(
                                shade,
                                Offset(rightTrimX, 0f),
                                Size(size.width - rightTrimX, stripHeight)
                            )
                        }
                    }

                    keyframeFrames.forEach { frame ->
                        val centreX = frame * cellWidth - scrollPx + cellWidth / 2f
                        if (centreX > -10f && centreX < size.width + 10f) {
                            val half = 4.dp.toPx()
                            val centreY = 7.dp.toPx()
                            val diamond = Path().apply {
                                moveTo(centreX, centreY - half)
                                lineTo(centreX + half, centreY)
                                lineTo(centreX, centreY + half)
                                lineTo(centreX - half, centreY)
                                close()
                            }
                            drawPath(diamond, Color.White.copy(alpha = 0.9f))
                        }
                    }

                    if (trimMode) {
                        val barWidth = 2.5.dp.toPx()
                        drawRect(
                            AccentPrimary,
                            Offset(leftTrimX - barWidth / 2f, 0f),
                            Size(barWidth, stripHeight)
                        )
                        drawRect(
                            AccentPrimary,
                            Offset(rightTrimX - barWidth / 2f, 0f),
                            Size(barWidth, stripHeight)
                        )
                        val gripWidth = 5.dp.toPx()
                        val gripHeight = 16.dp.toPx()
                        val gripTop = stripHeight / 2f - gripHeight / 2f
                        val radius = CornerRadius(2.5.dp.toPx(), 2.5.dp.toPx())
                        drawRoundRect(
                            Color.White,
                            Offset(leftTrimX - gripWidth / 2f, gripTop),
                            Size(gripWidth, gripHeight),
                            cornerRadius = radius
                        )
                        drawRoundRect(
                            Color.White,
                            Offset(rightTrimX - gripWidth / 2f, gripTop),
                            Size(gripWidth, gripHeight),
                            cornerRadius = radius
                        )
                    }

                    val playheadX = currentFrame * cellWidth - scrollPx + cellWidth / 2f
                    if (playheadX > -6f && playheadX < size.width + 6f) {
                        drawLine(
                            color = PlayheadColor,
                            start = Offset(playheadX, 0f),
                            end = Offset(playheadX, stripHeight),
                            strokeWidth = 2.dp.toPx()
                        )
                        val capWidth = 10.dp.toPx()
                        val capHeight = 6.dp.toPx()
                        drawRoundRect(
                            color = PlayheadColor,
                            topLeft = Offset(playheadX - capWidth / 2f, 0f),
                            size = Size(capWidth, capHeight),
                            cornerRadius = CornerRadius(3.dp.toPx(), 3.dp.toPx())
                        )
                    }
                }

                Box(
                    modifier = Modifier
                        .align(Alignment.CenterEnd)
                        .padding(end = 4.dp)
                        .size(30.dp)
                        .clip(RoundedCornerShape(8.dp))
                        .background(PanelSurfaceRaised.copy(alpha = 0.94f))
                        .border(1.dp, PanelBorder, RoundedCornerShape(8.dp))
                        .clickable(onClick = onAddMedia),
                    contentAlignment = Alignment.Center
                ) {
                    Icon(
                        imageVector = Icons.Filled.Add,
                        contentDescription = "Add media",
                        tint = AccentPrimary,
                        modifier = Modifier.size(18.dp)
                    )
                }
            }
        }
    }
}

private fun frameTimecode(frame: Int, fps: Double): String {
    val safeFps = if (fps > 0.0) fps else 24.0
    val totalSeconds = (frame / safeFps).toInt()
    val minutes = totalSeconds / 60
    val seconds = totalSeconds % 60
    val frames = (frame - totalSeconds * safeFps).roundToInt().coerceIn(0, 99)
    return String.format(Locale.US, "%02d:%02d:%02d", minutes, seconds, frames)
}
