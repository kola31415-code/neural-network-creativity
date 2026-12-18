package com.neurocreate

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.assertThrows
import org.junit.Test

class TextCorpusImporterTest {
    @Test
    fun convertsOrdinaryParagraphsIntoContinuationExamples() {
        val pairs = TextCorpusImporter.toTrainingPairs(
            "Первое предложение описывает тему. Второе предложение раскрывает её подробнее. Третье предложение завершает мысль."
        )
        assertTrue(pairs.size >= 2)
        assertTrue(pairs.first().first.startsWith("Продолжи текст:"))
        assertTrue(pairs.first().second.contains("Второе предложение"))
        assertTrue(pairs[1].first.contains("Первое предложение"))
        assertTrue(pairs.all { it.first.length <= 1_900 && it.second.length <= 500 })
    }

    @Test
    fun splitsLongSentencesWithoutDroppingWords() {
        val sentence = ("слово ").repeat(150).trim()
        val pairs = TextCorpusImporter.toTrainingPairs("$sentence. Следующий фрагмент текста.")
        assertTrue(pairs.isNotEmpty())
        assertTrue(pairs.all { it.first.length <= 1_900 && it.second.length <= 500 })
    }

    @Test
    fun rejectsEmptyOrTooShortCorpus() {
        assertThrows(IllegalArgumentException::class.java) {
            TextCorpusImporter.toTrainingPairs("   ")
        }
        assertThrows(IllegalArgumentException::class.java) {
            TextCorpusImporter.toTrainingPairs("Только одно предложение.")
        }
    }

    @Test
    fun rejectsOversizedCorpus() {
        assertThrows(IllegalArgumentException::class.java) {
            TextCorpusImporter.toTrainingPairs("а".repeat(6_001))
        }
    }
}
