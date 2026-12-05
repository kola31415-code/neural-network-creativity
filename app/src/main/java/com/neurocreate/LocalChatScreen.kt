package com.neurocreate

import android.content.Context
import android.util.Base64
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import java.security.KeyStore
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp

private data class StoredLine(val role: String, val text: String)

private class OfflineChatStore(context: Context) {
    private val prefs = context.getSharedPreferences("offline_chat_v2", Context.MODE_PRIVATE)
    private val key by lazy(LazyThreadSafetyMode.SYNCHRONIZED) { secretKey() }

    private fun secretKey(): SecretKey {
        val store = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
        (store.getKey(KEY_ALIAS, null) as? SecretKey)?.let { return it }
        val generator = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, "AndroidKeyStore")
        generator.init(
            KeyGenParameterSpec.Builder(
                KEY_ALIAS,
                KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT
            ).setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
                .setRandomizedEncryptionRequired(true)
                .build()
        )
        return generator.generateKey()
    }

    private fun encrypt(value: String): String {
        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
        cipher.init(Cipher.ENCRYPT_MODE, key)
        val payload = cipher.iv + cipher.doFinal(value.toByteArray(Charsets.UTF_8))
        return "enc:" + Base64.encodeToString(payload, Base64.NO_WRAP)
    }

    private fun decrypt(value: String): String {
        if (!value.startsWith("enc:")) {
            // One-time migration from the previous Base64-only format.
            return String(Base64.decode(value, Base64.NO_WRAP), Charsets.UTF_8)
        }
        val payload = Base64.decode(value.removePrefix("enc:"), Base64.NO_WRAP)
        require(payload.size > GCM_IV_BYTES) { "Повреждённая запись памяти" }
        val iv = payload.copyOfRange(0, GCM_IV_BYTES)
        val encrypted = payload.copyOfRange(GCM_IV_BYTES, payload.size)
        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
        cipher.init(Cipher.DECRYPT_MODE, key, GCMParameterSpec(GCM_TAG_BITS, iv))
        return String(cipher.doFinal(encrypted), Charsets.UTF_8)
    }

    fun read(key: String): List<String> {
        val stored = prefs.getString(key, "").orEmpty().lineSequence().filter { it.isNotBlank() }.toList()
        val decoded = stored.mapNotNull { runCatching { decrypt(it) }.getOrNull() }
        if (stored.any { !it.startsWith("enc:") } && decoded.isNotEmpty()) write(key, decoded)
        return decoded
    }

    fun write(key: String, values: List<String>) {
        prefs.edit().putString(key, values.joinToString("\n", transform = ::encrypt)).apply()
    }

    private companion object {
        const val KEY_ALIAS = "neuro_create_chat_storage_v1"
        const val GCM_IV_BYTES = 12
        const val GCM_TAG_BITS = 128
    }
}

internal object OfflineReplyEngine {
    private fun normalizeQuestion(value: String): String = value
        .lowercase(java.util.Locale.ROOT)
        .replace(Regex("[^\\\\p{L}\\\\p{N}\\\\s]"), " ")
        .replace(Regex("\\\\s+"), " ")
        .trim()

    fun reply(message: String, memories: List<String>, examples: List<Pair<String, String>>): String {
        val text = message.trim()
        val normalized = text.lowercase()
        val normalizedQuestion = normalizeQuestion(text)
        examples.lastOrNull { normalizeQuestion(it.first) == normalizedQuestion && normalizedQuestion.isNotEmpty() }
            ?.let { return it.second }
        if (normalized.contains("что ты помнишь") || normalized.contains("моя память")) {
            return if (memories.isEmpty()) "Память пока пуста. Напиши «Запомни: …», чтобы сохранить факт."
            else "Сохранённые факты:\n" + memories.mapIndexed { i, s -> "${i + 1}. $s" }.joinToString("\n")
        }
        if (normalized.startsWith("запомни:")) return "Записал в локальную память."
        if (normalized.contains("привет") || normalized == "здравствуй") return "Привет! Я работаю прямо на устройстве, без интернета."
        if (normalized.contains("как дела")) return "Я готов работать. Что обсудим?"
        if (normalized.contains("шаш")) return "Открой вкладку «Шашки» — там можно сыграть против локального алгоритма."
        if (normalized.contains("помощ") || normalized == "что ты умеешь") return "Я могу вести простой диалог, отдельно запоминать факты, отвечать на обученные тобой вопросы и играть в шашки. Я не являюсь большой языковой моделью."
        if (normalized.contains("спасибо")) return "Пожалуйста!"
        return "Я пока не умею свободно рассуждать как большая языковая модель. Мой локальный движок отвечает по правилам и сохранённым примерам. Добавь собственную пару «вопрос — ответ» в разделе обучения."
    }
}

@Composable
fun LocalChatScreen(modifier: Modifier = Modifier) {
    val context = LocalContext.current
    val store = remember(context) { OfflineChatStore(context) }
    var messages by remember { mutableStateOf(store.read("messages").mapNotNull { raw ->
        val split = raw.indexOf('|'); if (split < 0) null else StoredLine(raw.substring(0, split), raw.substring(split + 1))
    }.takeLast(300)) }
    var memories by remember { mutableStateOf(store.read("memories")) }
    var examples by remember { mutableStateOf(store.read("examples").mapNotNull { raw ->
        val split = raw.indexOf('|'); if (split < 0) null else raw.substring(0, split) to raw.substring(split + 1)
    }) }
    var input by remember { mutableStateOf("") }
    var memoryText by remember { mutableStateOf("") }
    var phrase by remember { mutableStateOf("") }
    var taughtReply by remember { mutableStateOf("") }
    var showTraining by remember { mutableStateOf(false) }
    val listState = rememberLazyListState()

    LaunchedEffect(messages.size) {
        if (messages.isNotEmpty()) listState.animateScrollToItem(messages.lastIndex)
    }

    fun saveMessages(value: List<StoredLine>) {
        val bounded = value.takeLast(300).map { it.copy(text = it.text.take(4_000)) }
        messages = bounded
        store.write("messages", bounded.map { "${it.role}|${it.text}" })
    }
    fun send() {
        val value = input.trim().take(4_000)
        if (value.isEmpty()) return
        input = ""
        val next = messages + StoredLine("user", value)
        if (value.lowercase().startsWith("запомни:")) {
            val fact = value.substringAfter(':').trim()
            if (fact.isNotBlank()) {
                memories = (memories + fact.take(2_000)).distinct().takeLast(100)
                store.write("memories", memories)
            }
        }
        val answer = OfflineReplyEngine.reply(value, memories, examples)
        saveMessages(next + StoredLine("assistant", answer))
    }

    Column(modifier.fillMaxSize().padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text("Офлайн-чат", style = MaterialTheme.typography.headlineSmall)
        Text("Не использует сеть и ничего не загружает. Факты хранятся отдельно, а ответы обучаются парами «вопрос → ответ». Это не полноценная LLM.", style = MaterialTheme.typography.bodySmall, color = Color.LightGray)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedButton(onClick = { saveMessages(emptyList()) }, modifier = Modifier.weight(1f)) { Text("Удалить чат") }
            OutlinedButton(onClick = { memories = emptyList(); store.write("memories", emptyList()) }, modifier = Modifier.weight(1f)) { Text("Очистить память") }
        }
        LazyColumn(state = listState, modifier = Modifier.weight(1f).fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            itemsIndexed(messages) { _, line ->
                Card(Modifier.fillMaxWidth(), colors = CardDefaults.cardColors(containerColor = if (line.role == "user") Color(0xFF292442) else Color(0xFF172B2B)), shape = RoundedCornerShape(14.dp)) {
                    Column(Modifier.padding(10.dp)) {
                        Text(if (line.role == "user") "Ты" else "Помощник", style = MaterialTheme.typography.labelMedium)
                        Text(line.text)
                    }
                }
            }
        }
        OutlinedTextField(input, { input = it }, Modifier.fillMaxWidth(), label = { Text("Сообщение") }, maxLines = 3)
        Button(onClick = { send() }, modifier = Modifier.fillMaxWidth()) { Text("Отправить") }
        OutlinedButton(onClick = { showTraining = !showTraining }, modifier = Modifier.fillMaxWidth()) { Text(if (showTraining) "Скрыть обучение" else "Обучение и память") }
        if (showTraining) {
            Text("Факты в памяти: ${memories.size} · обученные вопросы: ${examples.size}")
            OutlinedTextField(memoryText, { memoryText = it }, Modifier.fillMaxWidth(), label = { Text("Факт для памяти") })
            Button(onClick = {
                if (memoryText.isNotBlank()) { memories = (memories + memoryText.trim().take(2_000)).distinct().takeLast(100); store.write("memories", memories); memoryText = "" }
            }, modifier = Modifier.fillMaxWidth()) { Text("Сохранить факт") }
            OutlinedTextField(phrase, { phrase = it }, Modifier.fillMaxWidth(), label = { Text("Вопрос пользователя…") })
            OutlinedTextField(taughtReply, { taughtReply = it }, Modifier.fillMaxWidth(), label = { Text("Ответ на этот вопрос…") })
            Button(onClick = {
                if (phrase.isNotBlank() && taughtReply.isNotBlank()) {
                    examples = (examples + (phrase.trim().take(500) to taughtReply.trim().take(2_000))).takeLast(100)
                    store.write("examples", examples.map { "${it.first}|${it.second}" })
                    phrase = ""; taughtReply = ""
                }
            }, modifier = Modifier.fillMaxWidth()) { Text("Обучить: вопрос → ответ") }
            OutlinedButton(onClick = { examples = emptyList(); store.write("examples", emptyList()) }, modifier = Modifier.fillMaxWidth()) { Text("Удалить все вопросы и ответы") }
        }
    }
}
