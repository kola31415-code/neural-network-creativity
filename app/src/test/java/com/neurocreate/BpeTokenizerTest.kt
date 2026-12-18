package com.neurocreate

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertThrows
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
    fun longRepeatedSequenceRoundTripsAfterManyMerges() {
        val repeated = "абвгд".repeat(1_000)
        val tokenizer = BpeTokenizer.train(listOf(repeated, repeated), maxVocabSize = 512)
        val encoded = tokenizer.encode(repeated)
        assertTrue(encoded.size < repeated.toByteArray(Charsets.UTF_8).size)
        assertEquals(repeated, tokenizer.decode(encoded))
    }

    @Test
    fun byteFallbackCoversEveryPossibleByte() {
        val tokenizer = BpeTokenizer.train(listOf("ordinary text", "обычный текст"))
        val allBytes = ByteArray(256) { it.toByte() }
        val decoded = tokenizer.decode(IntArray(allBytes.size) { (allBytes[it].toInt() and 0xff) + BpeTokenizer.BYTE_OFFSET })
        assertEquals(String(allBytes, Charsets.UTF_8), decoded)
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
    fun tokenizerRejectsMergesThatReferenceSpecialTokens() {
        val bytes = ByteArrayOutputStream()
        DataOutputStream(bytes).use {
            it.writeByte(1)
            it.writeInt(1)
            it.writeInt(BpeTokenizer.EOS_ID)
            it.writeInt(BpeTokenizer.BYTE_OFFSET)
        }
        assertThrows(IllegalArgumentException::class.java) {
            DataInputStream(ByteArrayInputStream(bytes.toByteArray())).use { BpeTokenizer.readFrom(it) }
        }
    }

    @Test
    fun tokenizerRejectsExponentialTokenExpansionInCorruptCheckpoints() {
        val mergeCount = 17
        val bytes = ByteArrayOutputStream()
        DataOutputStream(bytes).use { output ->
            output.writeByte(1)
            output.writeInt(mergeCount)
            repeat(mergeCount) { index ->
                val previous = if (index == 0) BpeTokenizer.BYTE_OFFSET
                    else BpeTokenizer.BASE_VOCAB_SIZE + index - 1
                output.writeInt(previous)
                output.writeInt(previous)
            }
        }
        assertThrows(IllegalArgumentException::class.java) {
            DataInputStream(ByteArrayInputStream(bytes.toByteArray())).use { BpeTokenizer.readFrom(it) }
        }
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
