package com.neurocreate

/**
 * Converts ordinary prose into next-fragment prediction examples.
 *
 * Each example receives the preceding text as context and learns to predict
 * the next fragment. The generated prompt uses the same prompt/answer wrapper
 * as the chat model, so no separate training path or model format is required.
 */
object TextCorpusImporter {
    private const val MAX_CHUNK_CHARS = 300
    private const val MAX_CONTEXT_CHARS = 1_500
    private const val MAX_EXAMPLES = 20

    fun toTrainingPairs(text: String): List<Pair<String, String>> {
        val normalized = text.replace("\r\n", "\n").replace('\r', '\n').trim()
        require(normalized.isNotEmpty()) { "Вставь текст для обучения." }
        require(normalized.length <= 6_000) { "Текст не должен превышать 6 000 символов." }

        val chunks = splitIntoChunks(normalized)
        require(chunks.size >= 2) { "Добавь больше текста — нужно хотя бы два фрагмента." }

        val result = ArrayList<Pair<String, String>>()
        var context = chunks.first()
        for (index in 1 until chunks.size) {
            if (result.size >= MAX_EXAMPLES) break
            val prompt = "Продолжи текст:\n$context"
            val answer = chunks[index]
            if (prompt.length <= 1_900 && answer.isNotBlank() && answer.length <= 500) {
                result += prompt to answer
            }
            context = (context + "\n" + answer).takeLast(MAX_CONTEXT_CHARS)
        }
        require(result.isNotEmpty()) { "Не удалось сформировать примеры из этого текста." }
        return result
    }

    private fun splitIntoChunks(text: String): List<String> {
        val sentences = text.split(Regex("(?<=[.!?…])\\s+|\\n+"))
            .map { it.trim() }
            .filter { it.isNotEmpty() }
        val chunks = ArrayList<String>()
        var current = StringBuilder()

        fun flush() {
            if (current.isNotEmpty()) {
                chunks += current.toString().trim()
                current = StringBuilder()
            }
        }

        for (sentence in sentences) {
            if (sentence.length > MAX_CHUNK_CHARS) {
                flush()
                var part = StringBuilder()
                for (word in sentence.split(Regex("\\s+"))) {
                    if (word.length > MAX_CHUNK_CHARS) {
                        if (part.isNotEmpty()) {
                            chunks += part.toString()
                            part = StringBuilder()
                        }
                        word.chunked(MAX_CHUNK_CHARS).forEach { chunks += it }
                    } else if (part.isEmpty()) {
                        part.append(word)
                    } else if (part.length + 1 + word.length <= MAX_CHUNK_CHARS) {
                        part.append(' ').append(word)
                    } else {
                        chunks += part.toString()
                        part = StringBuilder(word)
                    }
                }
                if (part.isNotEmpty()) chunks += part.toString()
            } else if (current.isEmpty()) {
                current.append(sentence)
            } else if (current.length + 1 + sentence.length <= MAX_CHUNK_CHARS) {
                current.append(' ').append(sentence)
            } else {
                flush()
                current.append(sentence)
            }
        }
        flush()
        return chunks.filter { it.isNotBlank() }
    }
}
