package com.neurocreate

/**
 * Builds a bounded dialogue-aware prompt for the character model.
 * Keeps recent turns in order and leaves room for the current user message.
 */
internal object DialogueContext {
    private const val MAX_HISTORY_TURNS = 6
    private const val MAX_HISTORY_CHARS = 1_000
    private const val MAX_CURRENT_CHARS = 1_000

    fun build(history: List<Pair<Boolean, String>>, currentMessage: String): String {
        val recent = history
            .filter { it.second.isNotBlank() }
            .takeLast(MAX_HISTORY_TURNS)
        val transcript = StringBuilder()
        var remaining = MAX_HISTORY_CHARS
        for ((isUser, rawText) in recent) {
            if (remaining <= 0) break
            val role = if (isUser) "Пользователь" else "Нейросеть"
            val text = rawText.trim().take(remaining)
            if (text.isEmpty()) continue
            if (transcript.isNotEmpty()) transcript.append('\n')
            transcript.append(role).append(": ").append(text)
            remaining -= text.length
        }
        val current = currentMessage.trim().take(MAX_CURRENT_CHARS)
        return buildString {
            if (transcript.isNotEmpty()) {
                append("Контекст предыдущего диалога:\n")
                append(transcript)
                append("\n")
            }
            append("Текущий запрос пользователя: ")
            append(current)
        }
    }
}
