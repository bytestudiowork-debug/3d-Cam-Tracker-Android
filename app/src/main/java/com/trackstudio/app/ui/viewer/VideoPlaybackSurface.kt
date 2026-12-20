package com.trackstudio.app.ui.viewer

import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.viewinterop.AndroidView
import androidx.media3.exoplayer.ExoPlayer
import androidx.media3.ui.PlayerView
import android.view.LayoutInflater
import com.trackstudio.app.R

@Composable
internal fun VideoPlaybackSurface(
    player: ExoPlayer,
    modifier: Modifier = Modifier
) {
    AndroidView(
        factory = { context ->
            (LayoutInflater.from(context).inflate(R.layout.view_video_playback, null, false) as PlayerView)
                .apply { this.player = player }
        },
        update = { view ->
            if (view.player !== player) view.player = player
        },
        modifier = modifier
    )
}
