package com.trackstudio.app.planar

/** Batch entry point into the existing COLMAP SIFT brute-force matcher. */
internal object ColmapSiftBatchMatcher {
    private const val DESCRIPTOR_LENGTH = 128
    private const val MAXIMUM_QUERIES = 512
    private const val MAXIMUM_CANDIDATES = 2048

    private val available: Boolean = try {
        System.loadLibrary("trackstudio_camera")
        true
    } catch (_: UnsatisfiedLinkError) {
        false
    }

    fun matchMany(
        queryDescriptors: ByteArray,
        queryCount: Int,
        candidateDescriptors: ByteArray,
        candidateCount: Int
    ): List<Pair<Int, Int>> {
        if (!available || queryCount !in 2..MAXIMUM_QUERIES ||
            candidateCount !in 2..MAXIMUM_CANDIDATES ||
            queryDescriptors.size != queryCount * DESCRIPTOR_LENGTH ||
            candidateDescriptors.size != candidateCount * DESCRIPTOR_LENGTH
        ) return emptyList()

        val pairs = nativeMatchMany(
            queryDescriptors, queryCount, candidateDescriptors, candidateCount
        ) ?: return emptyList()
        if (pairs.size % 2 != 0) return emptyList()
        return buildList(pairs.size / 2) {
            var index = 0
            while (index < pairs.size) {
                val query = pairs[index]
                val candidate = pairs[index + 1]
                if (query in 0 until queryCount && candidate in 0 until candidateCount) {
                    add(query to candidate)
                }
                index += 2
            }
        }
    }

    private external fun nativeMatchMany(
        queryDescriptors: ByteArray,
        queryCount: Int,
        candidateDescriptors: ByteArray,
        candidateCount: Int
    ): IntArray?
}
