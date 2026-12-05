package com.neurocreate

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Test

class OfflineReplyEngineTest {
    @Test
    fun learnedQuestionMatchesDifferentCaseAndPunctuation() {
        val answer = OfflineReplyEngine.reply(
            "  Какая   столица Франции?! ",
            emptyList(),
            listOf("Какая столица Франции" to "Париж.")
        )
        assertEquals("Париж.", answer)
    }

    @Test
    fun learnedQuestionDoesNotMatchOnlyASubstring() {
        val answer = OfflineReplyEngine.reply(
            "Какая столица Франции и Германии?",
            emptyList(),
            listOf("Какая столица Франции?" to "Париж.")
        )
        assertNotEquals("Париж.", answer)
    }

    @Test
    fun factsRemainSeparateFromQuestionAnswerTraining() {
        val answer = OfflineReplyEngine.reply(
            "Что ты помнишь?",
            listOf("Любимый цвет — синий"),
            emptyList()
        )
        assertEquals("Сохранённые факты:\\n1. Любимый цвет — синий", answer)
    }
}
