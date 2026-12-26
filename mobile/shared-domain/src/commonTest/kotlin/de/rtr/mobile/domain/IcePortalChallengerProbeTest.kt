package de.rtr.mobile.domain

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class IcePortalChallengerProbeTest {

    @Test
    fun adversarialCoordinatesAndSpeedRejectedEvenWhenGpsValid() {
        val cases = listOf(
            Double.NaN to 10.0,
            51.0 to Double.NaN,
            Double.POSITIVE_INFINITY to 10.0,
            51.0 to Double.NEGATIVE_INFINITY,
            0.0 to 0.0,
            -0.0 to -0.0,
            90.0001 to 10.0,
            -90.0001 to 10.0,
            51.0 to 180.0001,
            51.0 to -180.0001,
        )
        for ((lat, lon) in cases) {
            val dto = IcePortalStatusDto(
                speed = -15.0,
                gpsStatus = "VALID",
                latitude = lat,
                longitude = lon,
                serverTime = 1_766_750_000_000L,
                trainType = "ICE",
            )
            val (telemetry, _, snap) = IcePortalDomain.toTelemetryAndAnchors(dto, null, 1_766_750_000_000L)
            assertNotNull(telemetry, "Expected telemetry for ($lat, $lon)")
            assertNull(telemetry.speedKmh, "Negative speed must be rejected for ($lat, $lon)")
            assertNotNull(snap)
            assertFalse(snap.gpsValid, "Expected gpsValid=false for ($lat, $lon)")
            assertNull(snap.lat, "Expected null lat for ($lat, $lon)")
            assertNull(snap.lon, "Expected null lon for ($lat, $lon)")
            assertNull(snap.speedMps, "Negative speed must yield null speedMps")
        }

        // Zero speed is valid stationary speed
        val zeroSpeedDto = IcePortalStatusDto(
            speed = 0.0,
            gpsStatus = "INVALID",
            latitude = 0.0,
            longitude = 0.0,
            serverTime = 1_766_750_000_000L,
            trainType = "ICE",
        )
        val (telZero, _, snapZero) = IcePortalDomain.toTelemetryAndAnchors(zeroSpeedDto, null, 1_766_750_000_000L)
        assertEquals(0.0, telZero?.speedKmh)
        assertEquals(0.0, snapZero?.speedMps)
        assertFalse(snapZero!!.gpsValid)

        // NaN speed must be rejected
        val nanSpeedDto = zeroSpeedDto.copy(speed = Double.NaN)
        val (telNan, _, snapNan) = IcePortalDomain.toTelemetryAndAnchors(nanSpeedDto, null, 1_766_750_000_000L)
        assertNull(telNan?.speedKmh)
        assertNull(snapNan?.speedMps)
    }

    @Test
    fun edgeTrainNumbersDoNotCollideAndFluegelzugVariantsMatch() {
        // Substring non-collision
        assertFalse(IcePortalDomain.matchesTrain("ICE 109", "ICE 1091", "ICE"))
        assertFalse(IcePortalDomain.matchesTrain("ICE 1091", "ICE 109", "ICE"))
        assertFalse(IcePortalDomain.matchesTrain("ICE 88", "ICE 881", "ICE"))
        assertFalse(IcePortalDomain.matchesTrain("ICE 881", "ICE 88", "ICE"))

        // Sprinter & Flügelzug variants
        val sprinterLabel = IcePortalDomain.formatTrainLabel("ICE Sprinter", "541/551")
        assertEquals("ICE 541/551", sprinterLabel)
        assertTrue(IcePortalDomain.matchesTrain(sprinterLabel, "ICE 541", "ICE"))
        assertTrue(IcePortalDomain.matchesTrain(sprinterLabel, "ICE 551", "ICE"))
        assertTrue(IcePortalDomain.matchesTrain("ICE 541/ICE 551", "ICE 551", "ICE"))
        assertTrue(IcePortalDomain.matchesTrain("ICE 541 / 551", "ICE 541", "ICE"))
    }

    @Test
    fun evaMismatchAndEmptyStopsFallbackCleanly() {
        val status = IcePortalStatusDto(speed = 150.0, gpsStatus = "INVALID", trainType = "ICE")
        val stop1 = IcePortalStopEntryDto(
            station = IcePortalStationDto(evaNr = "8011160_00", name = "Berlin Hbf"),
            info = IcePortalStopRunInfoDto(passed = true),
        )
        val stop2 = IcePortalStopEntryDto(
            station = IcePortalStationDto(evaNr = "8000152_00", name = "Hannover Hbf"),
            info = IcePortalStopRunInfoDto(passed = false),
        )
        // Mismatched actualNext & actualLast EVA -> falls back to passed==false (Hannover Hbf)
        val tripMismatch = IcePortalTripResponseDto(
            trip = IcePortalTripDto(
                trainType = "ICE",
                vzn = "881",
                stopInfo = IcePortalStopInfoDto(
                    actualNext = "9999999_00",
                    scheduledNext = null,
                    actualLast = "8888888_00",
                ),
                stops = listOf(stop1, stop2),
            ),
        )
        val (tel, anchors, _) = IcePortalDomain.toTelemetryAndAnchors(status, tripMismatch, 1_766_750_000_000L)
        assertEquals("Hannover Hbf", tel?.nextStop?.name)
        assertEquals("Berlin Hbf", anchors.first().name)

        // Empty stops[] -> no crash, nextStop=null, anchors empty
        val tripEmptyStops = IcePortalTripResponseDto(
            trip = IcePortalTripDto(trainType = "ICE", vzn = "881", stops = emptyList()),
        )
        val (telEmpty, anchorsEmpty, _) = IcePortalDomain.toTelemetryAndAnchors(status, tripEmptyStops, 1_766_750_000_000L)
        assertEquals("ICE 881", telEmpty?.trainLabel)
        assertNull(telEmpty?.nextStop)
        assertTrue(anchorsEmpty.isEmpty())
    }
}
