package com.neurocreate

import java.io.DataInput
import java.io.DataOutput
import java.nio.charset.StandardCharsets

/**
 * Deterministic byte-level BPE tokenizer.
 *
 * IDs 0..3 are reserved (PAD, UNK, BOS, EOS), IDs 4..259 are raw UTF-8 bytes,
 * and learned merges start at 260. Byte fallback means every Unicode string
 * remains representable even when it was absent from the training corpus.
 */
class BpeTokenizer private constructor(
    private val merges: List<Pair<Int, Int>>,
    private val legacyAlphabet: String? = null
) {
    val isLegacy: Boolean get() = legacyAlphabet != null
    val endTokenId: Int get() = if (legacyAlphabet != null) legacyIds['\n'] ?: 0 else EOS_ID
    val vocabSize: Int
        get() = if (legacyAlphabet != null) legacyAlphabet.length else BASE_VOCAB_SIZE + merges.size

    private val legacyIds by lazy {
        legacyAlphabet?.withIndex()?.associate { it.value to it.index }.orEmpty()
    }

    fun encode(text: String): IntArray {
        if (legacyAlphabet != null) {
            return text.lowercase().map { legacyIds[it] ?: (legacyIds[' '] ?: 0) }.toIntArray()
        }
        val ids = text.toByteArray(StandardCharsets.UTF_8).map { (it.toInt() and 0xff) + BYTE_OFFSET }.toMutableList()
        for ((mergeIndex, pair) in merges.withIndex()) {
            applyMerge(ids, pair.first, pair.second, BASE_VOCAB_SIZE + mergeIndex)
        }
        return ids.toIntArray()
    }

    fun decode(ids: IntArray): String {
        if (legacyAlphabet != null) {
            return buildString {
                ids.forEach { id -> if (id in legacyAlphabet.indices) append(legacyAlphabet[id]) }
            }
        }
        val bytes = ArrayList<Byte>(ids.size * 2)
        val pending = ArrayDeque<Int>()
        for (index in ids.indices.reversed()) pending.addLast(ids[index])
        while (pending.isNotEmpty()) {
            val id = pending.removeLast()
            when {
                id in BYTE_OFFSET until BASE_VOCAB_SIZE -> bytes += (id - BYTE_OFFSET).toByte()
                id >= BASE_VOCAB_SIZE -> {
                    val merge = merges.getOrNull(id - BASE_VOCAB_SIZE) ?: continue
                    // Push right first so the left side is decoded first.
                    pending.addLast(merge.second)
                    pending.addLast(merge.first)
                }
                else -> Unit // Special tokens are not part of visible text.
            }
        }
        return String(bytes.toByteArray(), StandardCharsets.UTF_8)
    }

    /**
     * Compacts a sequence in place. Removing every matched item individually is quadratic
     * for long runs; a single tail truncation keeps each merge pass linear.
     */
    private fun applyMerge(sequence: MutableList<Int>, left: Int, right: Int, merged: Int) {
        var read = 0
        var write = 0
        val originalSize = sequence.size
        while (read < originalSize) {
            if (read + 1 < originalSize && sequence[read] == left && sequence[read + 1] == right) {
                sequence[write++] = merged
                read += 2
            } else {
                sequence[write++] = sequence[read++]
            }
        }
        if (write < originalSize) sequence.subList(write, originalSize).clear()
    }

    fun writeTo(output: DataOutput) {
        if (legacyAlphabet != null) {
            output.writeByte(0)
            output.writeUTF(legacyAlphabet)
        } else {
            output.writeByte(1)
            output.writeInt(merges.size)
            merges.forEach { (left, right) ->
                output.writeInt(left)
                output.writeInt(right)
            }
        }
    }

    companion object {
        const val PAD_ID = 0
        const val UNK_ID = 1
        const val BOS_ID = 2
        const val EOS_ID = 3
        const val BYTE_OFFSET = 4
        const val BASE_VOCAB_SIZE = 260
        const val DEFAULT_MAX_VOCAB = 512
        private const val MAX_MERGED_TOKEN_BYTES = 120_000

        fun train(
            texts: List<String>,
            maxVocabSize: Int = DEFAULT_MAX_VOCAB,
            minPairFrequency: Int = 2
        ): BpeTokenizer {
            require(texts.isNotEmpty())
            require(maxVocabSize in BASE_VOCAB_SIZE..2_048)
            require(minPairFrequency >= 2)
            val corpus = texts.map { text ->
                text.toByteArray(StandardCharsets.UTF_8)
                    .map { (it.toInt() and 0xff) + BYTE_OFFSET }
                    .toMutableList()
            }.toMutableList()
            val learned = ArrayList<Pair<Int, Int>>(maxVocabSize - BASE_VOCAB_SIZE)
            for (mergeRound in 0 until (maxVocabSize - BASE_VOCAB_SIZE)) {
                val counts = HashMap<Long, Int>()
                corpus.forEach { sequence ->
                    for (i in 0 until sequence.lastIndex) {
                        val key = pairKey(sequence[i], sequence[i + 1])
                        counts[key] = (counts[key] ?: 0) + 1
                    }
                }
                val best = counts.entries
                    .asSequence()
                    .filter { it.value >= minPairFrequency }
                    .maxWithOrNull(compareBy<Map.Entry<Long, Int>> { it.value }.thenBy { -it.key })
                    ?: break
                val left = (best.key ushr 32).toInt()
                val right = best.key.toInt()
                val newId = BASE_VOCAB_SIZE + learned.size
                learned += left to right
                corpus.forEach { sequence ->
                    applyMerge(sequence, left, right, newId)
                }
            }
            return BpeTokenizer(learned)
        }

        fun readFrom(input: DataInput): BpeTokenizer = when (input.readUnsignedByte()) {
            0 -> legacy(input.readUTF())
            1 -> {
                val count = input.readInt().also { require(it in 0..(2_048 - BASE_VOCAB_SIZE)) }
                val tokenByteLengths = IntArray(BASE_VOCAB_SIZE + count).apply {
                    for (id in BYTE_OFFSET until BASE_VOCAB_SIZE) this[id] = 1
                }
                val merges = List(count) {
                    val left = input.readInt()
                    val right = input.readInt()
                    require(left in BYTE_OFFSET until BASE_VOCAB_SIZE + it &&
                        right in BYTE_OFFSET until BASE_VOCAB_SIZE + it) {
                        "BPE-слияние ссылается на недопустимый токен."
                    }
                    val expandedLength = tokenByteLengths[left].toLong() + tokenByteLengths[right]
                    require(expandedLength <= MAX_MERGED_TOKEN_BYTES) {
                        "BPE-токен превышает безопасный размер."
                    }
                    tokenByteLengths[BASE_VOCAB_SIZE + it] = expandedLength.toInt()
                    left to right
                }
                BpeTokenizer(merges)
            }
            else -> throw IllegalArgumentException("Неизвестный тип токенизатора.")
        }

        /** Compatibility tokenizer for models saved before byte-level BPE. */
        fun legacy(alphabet: String): BpeTokenizer {
            require(alphabet.isNotEmpty() && alphabet.length <= 512)
            return BpeTokenizer(emptyList(), alphabet)
        }

        private fun applyMerge(sequence: MutableList<Int>, left: Int, right: Int, merged: Int) {
            var read = 0
            var write = 0
            val originalSize = sequence.size
            while (read < originalSize) {
                if (read + 1 < originalSize && sequence[read] == left && sequence[read + 1] == right) {
                    sequence[write++] = merged
                    read += 2
                } else {
                    sequence[write++] = sequence[read++]
                }
            }
            if (write < originalSize) sequence.subList(write, originalSize).clear()
        }

        private fun pairKey(left: Int, right: Int): Long =
            (left.toLong() shl 32) or (right.toLong() and 0xffffffffL)
    }
}
