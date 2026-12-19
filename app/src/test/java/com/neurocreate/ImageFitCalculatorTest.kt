package com.neurocreate

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ImageFitCalculatorTest {
    @Test
    fun squareImageFillsTheCanvas() {
        val fit = ImageFitCalculator.fit(1024, 1024)
        assertEquals(0f, fit.left, 1e-6f)
        assertEquals(0f, fit.top, 1e-6f)
        assertEquals(32f, fit.width, 1e-6f)
        assertEquals(32f, fit.height, 1e-6f)
    }

    @Test
    fun wideRectangleKeepsAspectRatioAndGetsVerticalPadding() {
        val fit = ImageFitCalculator.fit(1600, 400)
        assertEquals(32f, fit.width, 1e-6f)
        assertEquals(8f, fit.height, 1e-6f)
        assertEquals(12f, fit.top, 1e-6f)
        assertEquals(0f, fit.left, 1e-6f)
    }

    @Test
    fun tallRectangleKeepsAspectRatioAndGetsHorizontalPadding() {
        val fit = ImageFitCalculator.fit(300, 1200)
        assertEquals(8f, fit.width, 1e-6f)
        assertEquals(32f, fit.height, 1e-6f)
        assertEquals(12f, fit.left, 1e-6f)
        assertEquals(0f, fit.top, 1e-6f)
    }

    @Test
    fun extremePanoramaStillFitsInsideTarget() {
        val fit = ImageFitCalculator.fit(12000, 300)
        assertTrue(fit.left >= 0f && fit.top >= 0f)
        assertTrue(fit.left + fit.width <= 32f + 1e-5f)
        assertTrue(fit.top + fit.height <= 32f + 1e-5f)
        assertEquals(0.8f, fit.height, 1e-5f)
    }
}
