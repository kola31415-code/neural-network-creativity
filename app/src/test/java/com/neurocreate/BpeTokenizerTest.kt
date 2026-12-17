package com.neurocreate

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream

class BpeTokenizerTest {
    @Test
    fun byteFallbackRoundTripsRussianEnglishPunctuationAndEmoji() {
        val tokenizer = BpeTokenizer.train(listOf("привет привет мир hello hello", "данные и обучение"))
        val text = "Привет, мир! Hello — нейросеть 🤖"
        assertEquals(text, tokenizer.decode(tokenizer.encode(text)))
    }

    @Test
    fun repeatedSequencesCreateSubwordMergesAndShorterEncoding() {
        val tokenizer = BpeTokenizer.train(
            listOf("нейросеть нейросеть нейросеть обучение обучение", "нейросеть обучение"),
            maxVocabSize = 320
        )
        assertTrue(tokenizer.vocabSize > BpeTokenizer.BASE_VOCAB_SIZE)
        val rawByteCount = "нейросеть".toByteArray(Charsets.UTF_8).size
        assertTrue(tokenizer.encode("нейросеть").size < rawByteCount)
    }

    @Test
    fun tokenizerSerializationPreservesVocabularyAndEncoding() {
        val tokenizer = BpeTokenizer.train(listOf("машинное обучение машинное обучение", "нейронная сеть"))
        val bytes = ByteArrayOutputStream()
        DataOutputStream(bytes).use { tokenizer.writeTo(it) }
        val restored = DataInputStream(ByteArrayInputStream(bytes.toByteArray())).use { BpeTokenizer.readFrom(it) }
        val sample = "машинное обучение — тест 🤖"
        assertArrayEquals(tokenizer.encode(sample), restored.encode(sample))
        assertEquals(tokenizer.decode(tokenizer.encode(sample)), restored.decode(restored.encode(sample)))
    }

    @Test
    fun legacyCharacterTokenizerRemainsCompatible() {
        val alphabet = " абвг\n"
        val tokenizer = BpeTokenizer.legacy(alphabet)
        assertTrue(tokenizer.isLegacy)
        assertEquals(alphabet.length, tokenizer.vocabSize)
        assertEquals("абв", tokenizer.decode(tokenizer.encode("абв")))
    }
}
