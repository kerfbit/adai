package com.adai.ops.network.dto

import kotlinx.serialization.json.Json
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

// TD-558: GET /api/sessions/{key}/metrics/sample-quality (TD-273). The server writes a statistic that
// isn't finite as null. Same Json settings as ApiClientProvider's.
class SampleQualityDtoTest {
    private val json = Json {
        ignoreUnknownKeys = true
        isLenient = true
        explicitNulls = false
    }

    @Test
    fun `a report decodes with its statistics and lowest pairs`() {
        val response = json.decodeFromString<SampleQualityResponseDto>(
            """{"session_key":"1-Alexandrite","count":1,"reports":[
              {"timestamp":1793830000,"epoch":2,"source":"loss","split":"validation","count":2,
               "mean":0.0127,"min":0.0089,"p10":0.0096,"median":0.0127,"p90":0.0157,"max":0.0164,
               "lowest":[{"quality":0.0089,"input_text":"question 9","target_text":"answer 9"}]}]}""",
        )
        assertEquals("1-Alexandrite", response.session_key)
        val r = response.reports.single()
        assertEquals(2, r.epoch)
        assertEquals("loss", r.source)
        assertEquals("validation", r.split)
        assertEquals(2, r.count)
        assertEquals(0.0127, r.mean!!, 1e-12)
        assertEquals(0.0096, r.p10!!, 1e-12)
        assertEquals(0.0089, r.lowest.single().quality!!, 1e-12)
        assertEquals("question 9", r.lowest.single().input_text)
        assertEquals("answer 9", r.lowest.single().target_text)
    }

    @Test
    fun `null statistics decode as null`() {
        val r = json.decodeFromString<SampleQualityReportDto>(
            """{"epoch":1,"source":"generation","split":"train","count":0,"mean":null,"min":null,"p10":null,
               "median":null,"p90":null,"max":null,"lowest":[{"quality":null,"input_text":"a","target_text":"b"}]}""",
        )
        assertNull(r.mean)
        assertNull(r.p10)
        assertNull(r.median)
        assertNull(r.max)
        assertNull(r.lowest.single().quality)
    }

    @Test
    fun `missing and unknown fields are tolerated`() {
        val response = json.decodeFromString<SampleQualityResponseDto>(
            """{"reports":[{"epoch":3,"split":"train","new_field":1}],"extra":true}""",
        )
        val r = response.reports.single()
        assertEquals(3, r.epoch)
        assertEquals("", r.source)
        assertNull(r.mean)
        assertTrue(r.lowest.isEmpty())
        assertTrue(json.decodeFromString<SampleQualityResponseDto>("{}").reports.isEmpty())
    }
}
