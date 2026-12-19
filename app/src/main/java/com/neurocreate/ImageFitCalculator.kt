package com.neurocreate

/** Aspect-preserving destination rectangle for fitting an image inside a fixed canvas. */
data class ImageFit(
    val left: Float,
    val top: Float,
    val width: Float,
    val height: Float
)

object ImageFitCalculator {
    fun fit(
        sourceWidth: Int,
        sourceHeight: Int,
        targetWidth: Int = 32,
        targetHeight: Int = 32
    ): ImageFit {
        require(sourceWidth > 0 && sourceHeight > 0)
        require(targetWidth > 0 && targetHeight > 0)
        val scale = minOf(
            targetWidth.toDouble() / sourceWidth,
            targetHeight.toDouble() / sourceHeight
        )
        val width = (sourceWidth * scale).toFloat()
        val height = (sourceHeight * scale).toFloat()
        return ImageFit(
            left = (targetWidth - width) / 2f,
            top = (targetHeight - height) / 2f,
            width = width,
            height = height
        )
    }
}
