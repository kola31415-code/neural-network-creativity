package com.neurocreate

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class DialogueContextTest {
    @Test
    fun includesOnlyRecentTurnsAndCurrentMessageInOrder() {
        val history = listOf(
            true to "старое сообщение",
            false to "архивный ответ",
            true to "предыдущее сообщение",
            false to "предыдущий ответ",
            true to "ещё более старый вопрос",
            false to "ещё более старый ответ",
            true to "Как меня зовут?",
            false to "Ты пока не называл имя."
        )

        val prompt = DialogueContext.build(history, "Меня зовут Геоан.")

        assertFalse(prompt.contains("старое сообщение"))
        assertFalse(prompt.contains("архивный ответ"))
        assertTrue(prompt.contains("предыдущее сообщение"))
        assertTrue(prompt.contains("Как меня зовут?"))
        assertTrue(prompt.contains("Ты пока не называл имя."))
        assertTrue(prompt.contains("Текущий запрос пользователя: Меня зовут Геоан."))
        assertTrue(prompt.indexOf("Как меня зовут?") < prompt.indexOf("Ты пока не называл имя."))
    }

    @Test
    fun boundsHistoryAndCurrentMessageLength() {
        val history = (1..10).map { true to "сообщение-$it-" + "x".repeat(300) }
        val prompt = DialogueContext.build(history, "z".repeat(2_000))

        assertTrue(prompt.length < 2_100)
        assertFalse(prompt.contains("сообщение-1-"))
        assertTrue(prompt.contains("сообщение-10-"))
    }

    @Test
    fun supportsEmptyHistory() {
        assertTrue(
            DialogueContext.build(emptyList(), "Привет")
                .endsWith("Текущий запрос пользователя: Привет")
        )
    }
}
