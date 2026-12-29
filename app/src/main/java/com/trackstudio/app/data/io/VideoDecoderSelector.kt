package com.trackstudio.app.data.io

import android.media.MediaCodecInfo
import android.media.MediaCodecList
import android.os.Build
import java.util.Locale

/**
 * Chooses a decoder only after checking its declared MIME and size/rate
 * capabilities. API 26 compatibility is maintained: hardwareAccelerated is
 * used only on API 29+, with conservative name/vendor heuristics on Oreo.
 */
object VideoDecoderSelector {
    enum class IoMode { ASYNC_CALLBACK, SYNC_LEGACY }

    data class Candidate(
        val codecName: String,
        val mime: String,
        val hardware: Boolean,
        val supportsRequestedSize: Boolean,
        val supportsRequestedRate: Boolean,
        val score: Int
    )

    data class Policy(
        val allowSoftware: Boolean = true,
        val allowSoftwareOnlyWhenHardwareSlow: Boolean = false,
        val preferAsync: Boolean = true,
        val asyncDenylist: Set<String> = emptySet()
    )

    data class Selection(
        val candidates: List<Candidate>,
        val ioModeByCodec: Map<String, IoMode>,
        val hardwareDecoderAvailable: Boolean
    )

    fun select(
        mime: String,
        width: Int,
        height: Int,
        frameRate: Double?,
        policy: Policy = Policy()
    ): Selection {
        val codecs = runCatching {
            MediaCodecList(MediaCodecList.ALL_CODECS).codecInfos
        }.getOrElse {
            MediaCodecList(MediaCodecList.REGULAR_CODECS).codecInfos
        }
        val matching = codecs.mapNotNull { info ->
            if (info.isEncoder || info.name.contains(".secure", true) || info.supportedTypes.none { it.equals(mime, true) }) return@mapNotNull null
            val type = info.supportedTypes.first { it.equals(mime, true) }
            val caps = runCatching { info.getCapabilitiesForType(type) }.getOrNull() ?: return@mapNotNull null
            val video = caps.videoCapabilities ?: return@mapNotNull null
            val sizeOk = runCatching { video.areSizeAndRateSupported(width, height, frameRate ?: 30.0) }.getOrDefault(false)
            val rateOk = frameRate == null || runCatching {
                video.supportedFrameRates.upper >= frameRate
            }.getOrDefault(false)
            val hardware = isHardware(info)
            val score = (if (hardware) 1000 else 0) + (if (sizeOk) 200 else -400) +
                (if (rateOk) 100 else -100) + (if (info.name.startsWith("c2.", true)) 10 else 0)
            Candidate(info.name, type, hardware, sizeOk, rateOk, score)
        }.sortedByDescending { it.score }

        val hasHardware = matching.any { it.hardware && it.supportsRequestedSize }
        val filtered = matching.filter { candidate ->
            candidate.supportsRequestedSize && candidate.supportsRequestedRate &&
                (candidate.hardware || policy.allowSoftware &&
                    (!policy.allowSoftwareOnlyWhenHardwareSlow || !hasHardware))
        }
        val modes = filtered.associate { candidate ->
            val denied = policy.asyncDenylist.any { candidate.codecName.contains(it, true) } ||
                isKnownAsyncUnreliable(candidate.codecName)
            candidate.codecName to if (policy.preferAsync && !denied) IoMode.ASYNC_CALLBACK else IoMode.SYNC_LEGACY
        }
        return Selection(filtered, modes, hasHardware)
    }

    private fun isHardware(info: MediaCodecInfo): Boolean {
        if (Build.VERSION.SDK_INT >= 29) return info.isHardwareAccelerated
        val name = info.name.lowercase(Locale.US)
        val software = name.startsWith("arc.") || name.startsWith("omx.google.") ||
            name.startsWith("omx.ffmpeg.") || name.startsWith("omx.sec.") ||
            name.startsWith("c2.android.") || name.startsWith("c2.google.") ||
            name.contains(".sw.") || name.contains("ffmpeg")
        return if (software) false else name.startsWith("omx.") || name.startsWith("c2.")
    }

    private fun isKnownAsyncUnreliable(name: String): Boolean {
        val lower = name.lowercase(Locale.US)
        // Conservative software/vendor exceptions for legacy Android devices.
        return lower.startsWith("omx.google.") || lower.startsWith("c2.android.") ||
            lower.contains("mtk") || lower.contains("qcom.avc.decoder")
    }
}
