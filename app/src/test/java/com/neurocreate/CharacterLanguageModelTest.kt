package com.neurocreate

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream

class CharacterLanguageModelTest {
    @Test fun tokenizerUsesOneTokenPerCharacter() {
        val text = "АяZz09"
        val tokens = CharacterTokenizer.encode(text)
        assertEquals(text.length, tokens.size)
        assertEquals('А', CharacterTokenizer.decode(tokens[0]))
        assertEquals('z', CharacterTokenizer.decode(tokens[3]))
        assertEquals('9', CharacterTokenizer.decode(tokens[5]))
    }
    @Test fun trainingUpdatesWeightsAndGenerationReturnsCharacters() {
        val model = CharacterLanguageModel.create(hiddenSize = 12, embeddingSize = 8, seed = 7)
        val before = ByteArrayOutputStream().also(model::writeTo).toByteArray()
        model.train(listOf("привет" to "здравствуй", "как дела" to "хорошо"), epochs = 2, learningRate = 0.03)
        val after = ByteArrayOutputStream().also(model::writeTo).toByteArray()
        assertTrue(before.indices.any { before[it] != after[it] })
        assertTrue(model.generate("Вход: привет\nВыход:", 20).length <= 20)
    }
    @Test fun savedModelRetainsItsWeights() {
        val model = CharacterLanguageModel.create(hiddenSize = 16, embeddingSize = 8, seed = 42)
        model.train(listOf("2+2" to "4"), epochs = 1)
        val bytes = ByteArrayOutputStream().also(model::writeTo).toByteArray()
        val restored = CharacterLanguageModel.readFrom(ByteArrayInputStream(bytes))
        val copy = ByteArrayOutputStream().also(restored::writeTo).toByteArray()
        assertEquals(bytes.toList(), copy.toList())
    }
    @Test(expected = IllegalArgumentException::class)
    fun rejectsInvalidEpochCount() {
        CharacterLanguageModel.create(hiddenSize = 8, embeddingSize = 8).train(listOf("a" to "b"), epochs = 0)
    }
}
