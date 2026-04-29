package com.example.yolotest

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint

object DetectionDrawer {
    private val boxPaint = Paint().apply {
        color = Color.RED
        style = Paint.Style.STROKE
        strokeWidth = 4f
        isAntiAlias = true
    }

    private val textPaint = Paint().apply {
        color = Color.WHITE
        style = Paint.Style.FILL
        textSize = 32f
        isAntiAlias = true
    }

    private val labelBackgroundPaint = Paint().apply {
        color = Color.argb(180, 0, 0, 0)
        style = Paint.Style.FILL
    }

    fun draw(bitmap: Bitmap, detections: List<DetectionResult>): Bitmap {
        val mutable = bitmap.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(mutable)

        for (detection in detections) {
            canvas.drawRect(detection.left, detection.top, detection.right, detection.bottom, boxPaint)
            val text = "${detection.label} ${(detection.confidence * 100).toInt()}%"
            val textWidth = textPaint.measureText(text)
            val top = (detection.top - 40f).coerceAtLeast(0f)
            canvas.drawRect(detection.left, top, detection.left + textWidth + 16f, top + 40f, labelBackgroundPaint)
            canvas.drawText(text, detection.left + 8f, top + 30f, textPaint)
        }
        return mutable
    }
}
