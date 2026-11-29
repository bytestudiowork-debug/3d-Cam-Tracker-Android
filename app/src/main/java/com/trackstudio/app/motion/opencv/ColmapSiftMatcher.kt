package com.trackstudio.app.motion.opencv

internal object ColmapSiftMatcher {
    private val available: Boolean = try {
        System.loadLibrary("trackstudio_camera")
        true
    } catch (_: UnsatisfiedLinkError) {
        false
    }

    fun match(anchorDescriptor: ByteArray, candidates: ByteArray, candidateCount: Int): Int? {
        if (!available || anchorDescriptor.size != DESCRIPTOR_LENGTH ||
            candidateCount < 2 || candidates.size != candidateCount * DESCRIPTOR_LENGTH
        ) return null
        val pair = nativeMatch(anchorDescriptor, candidates, candidateCount) ?: return null
        return pair.getOrNull(1)
    }

    private external fun nativeMatch(
        firstDescriptor: ByteArray,
        candidateDescriptors: ByteArray,
        candidateCount: Int
    ): IntArray?

    private const val DESCRIPTOR_LENGTH = 128
}
