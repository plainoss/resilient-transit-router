package de.rtr.mobile.domain

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class IcePortalDomainTest {

    @Test
    fun normalizeEvaNrStripsSuffixAndHandlesNullOrBlank() {
        assertEquals("8000105", IcePortalDomain.normalizeEvaNr("8000105_00"))
        assertEquals("8011160", IcePortalDomain.normalizeEvaNr(" 8011160_00 "))
        assertEquals("8000261", IcePortalDomain.normalizeEvaNr("8000261"))
        assertNull(IcePortalDomain.normalizeEvaNr(null))
        assertNull(IcePortalDomain.normalizeEvaNr("   "))
        assertNull(IcePortalDomain.normalizeEvaNr("_00"))
    }

    @Test
    fun normalizeTrainTypeHandlesVariants() {
        assertEquals("ICE", IcePortalDomain.normalizeTrainType("ICE"))
        assertEquals("ICE", IcePortalDomain.normalizeTrainType("ICE Sprinter"))
        assertEquals("ICE", IcePortalDomain.normalizeTrainType("ice-sprinter"))
        assertEquals("IC", IcePortalDomain.normalizeTrainType("IC2"))
        assertEquals("IC", IcePortalDomain.normalizeTrainType("IC 2"))
        assertEquals("ECE", IcePortalDomain.normalizeTrainType("ece"))
        assertEquals("", IcePortalDomain.normalizeTrainType("  "))
    }

    @Test
    fun formatTrainLabelDeduplicatesPrefixAndFallsBack() {
        assertEquals("ICE 881", IcePortalDomain.formatTrainLabel("ICE", "881"))
        assertEquals("ICE 881", IcePortalDomain.formatTrainLabel("ICE", "ICE 881"))
        assertEquals("ICE 881", IcePortalDomain.formatTrainLabel("ICE Sprinter", "ICE 881"))
        assertEquals("ICE 881", IcePortalDomain.formatTrainLabel("ICE", "ICE881"))
        assertEquals("ICE 541/551", IcePortalDomain.formatTrainLabel("ICE Sprinter", "541/551"))
        assertEquals("IC 2044", IcePortalDomain.formatTrainLabel("IC2", "IC 2044"))
        assertEquals("ICE 881", IcePortalDomain.formatTrainLabel(null, "ICE 881"))
        assertEquals("ICE", IcePortalDomain.formatTrainLabel("ICE", null))
        assertEquals("", IcePortalDomain.formatTrainLabel(null, null))
    }

    @Test
    fun canonicalTrainKeyAndMatchesTrainIncludingFluegelzug() {
        assertEquals("ICE881", IcePortalDomain.canonicalTrainKey("ICE 881"))
        assertEquals("ICE881", IcePortalDomain.canonicalTrainKey("ice-881"))
        assertTrue(IcePortalDomain.matchesTrain("ICE 881", "ICE 881", "ICE"))
        assertTrue(IcePortalDomain.matchesTrain("ICE 881", "881", "ICE"))
        assertTrue(IcePortalDomain.matchesTrain("ICE 881", "ICE 881", "FV"))
        assertTrue(IcePortalDomain.matchesTrain("ICE 541/551", "ICE 541", "ICE"))
        assertTrue(IcePortalDomain.matchesTrain("ICE 541/551", "551", "ICE"))
        assertTrue(IcePortalDomain.matchesTrain("ICE 541", "ICE 541/551", "ICE"))
        assertFalse(IcePortalDomain.matchesTrain("ICE 881", "ICE 882", "ICE"))
        assertFalse(IcePortalDomain.matchesTrain("", "ICE 881", "ICE"))
        assertFalse(IcePortalDomain.matchesTrain("ICE 881", "", ""))
    }

    @Test
    fun toTelemetryAndAnchorsUsesFallbackChainAndBothTrackAndCoordShapes() {
        val status = IcePortalStatusDto(
            speed = 216.0,
            gpsStatus = "VALID",
            latitude = 51.0,
            longitude = 10.0,
            serverTime = 1_766_750_000_000L,
            tzn = "Tz9007",
            trainType = "ICE",
            series = "412",
            wagonClass = "SECOND",
            internet = "HIGH",
        )
        // Case 1: actualNext -> scheduledNext -> !passed -> timestamp fallback
        val stop1 = IcePortalStopEntryDto(
            station = IcePortalStationDto(
                evaNr = "8011160_00",
                name = "Berlin Hbf",
                geocoordinates = IcePortalCoordsDto(52.525, 13.369),
            ),
            timetable = IcePortalTimetableDto(
                scheduledDepartureTime = 1_766_746_800_000L,
                actualDepartureTime = 1_766_746_920_000L,
            ),
            info = IcePortalStopRunInfoDto(passed = true),
        )
        val stop2 = IcePortalStopEntryDto(
            station = IcePortalStationDto(
                evaNr = "8000152_00",
                name = "Hannover Hbf",
                coordinate = IcePortalCoordsDto(52.376, 9.741),
            ),
            timetable = IcePortalTimetableDto(
                scheduledArrivalTime = 1_766_752_800_000L,
                actualArrivalTime = 1_766_753_100_000L,
                scheduledDepartureTime = 1_766_752_980_000L,
                actualDepartureTime = 1_766_753_280_000L,
            ),
            track = IcePortalTrackDto(scheduled = "7", actual = "9", changed = true),
            info = IcePortalStopRunInfoDto(passed = false),
        )
        val stop3 = IcePortalStopEntryDto(
            station = IcePortalStationDto(
                evaNr = "8000261_00",
                name = "München Hbf",
                geocoordinates = IcePortalCoordsDto(48.140, 11.558),
            ),
            timetable = IcePortalTimetableDto(
                scheduledArrivalTime = 1_766_768_400_000L,
                actualArrivalTime = 1_766_768_700_000L,
            ),
            info = IcePortalStopRunInfoDto(passed = false),
        )

        // Fallback via scheduledNext when actualNext is missing
        val tripScheduledNext = IcePortalTripResponseDto(
            trip = IcePortalTripDto(
                trainType = null, // fallback to status.trainType
                vzn = "881",
                stopInfo = IcePortalStopInfoDto(
                    scheduledNext = "8000152_00",
                    actualNext = null,
                    actualLast = "8011160_00",
                    finalStationName = "München Hbf",
                    finalStationEvaNr = "8000261_00",
                ),
                stops = listOf(stop1, stop2, stop3),
            ),
        )
        val (telemetry1, anchors1, snap1) = IcePortalDomain.toTelemetryAndAnchors(
            status = status,
            tripResp = tripScheduledNext,
            nowMs = 1_766_750_000_000L,
        )
        assertNotNull(telemetry1)
        assertEquals("ICE 881", telemetry1.trainLabel)
        assertEquals("ICE", telemetry1.trainType)
        assertEquals("881", telemetry1.trainNumber)
        assertEquals("Hannover Hbf", telemetry1.nextStop?.name)
        assertEquals("8000152", telemetry1.nextStop?.evaNr)
        assertEquals(5, telemetry1.nextStop?.delayMin)
        assertEquals("9", telemetry1.nextStop?.track)
        assertTrue(telemetry1.nextStop?.trackChanged == true)
        assertEquals("Berlin Hbf", anchors1.first().name)
        assertFalse(anchors1.first().isTerminus)
        assertTrue(anchors1.last().isTerminus)
        assertNotNull(snap1)
        assertTrue(snap1.gpsValid)
        assertEquals(60.0, snap1.speedMps!!, 0.001)

        // Fallback via timestamp when stopInfo & passed are absent
        val stopPast = stop1.copy(info = null)
        val stopFuture = stop2.copy(
            info = null,
            track = null,
            timetable = stop2.timetable?.copy(scheduledArrivalTrack = "7", actualArrivalTrack = "7"),
        )
        val stopTerm = stop3.copy(info = null)
        val tripTimestampFallback = IcePortalTripResponseDto(
            trip = IcePortalTripDto(
                trainType = "ICE Sprinter",
                vzn = "ICE 881",
                stopInfo = null,
                stops = listOf(stopPast, stopFuture, stopTerm),
            ),
        )
        val (telemetry2, _, _) = IcePortalDomain.toTelemetryAndAnchors(
            status = status.copy(gpsStatus = "INVALID", latitude = 0.0, longitude = 0.0),
            tripResp = tripTimestampFallback,
            nowMs = 1_766_750_000_000L,
        )
        assertNotNull(telemetry2)
        assertEquals(OnboardGpsValidity.INVALID, telemetry2.gpsValidity)
        assertEquals("Hannover Hbf", telemetry2.nextStop?.name)
        assertEquals("7", telemetry2.nextStop?.track)
        assertFalse(telemetry2.nextStop?.trackChanged == true)
    }

    @Test
    fun invalidGpsCoordinatesAreRejectedEvenWhenGpsStatusIsValid() {
        val zeroCoords = IcePortalStatusDto(
            speed = 120.0,
            gpsStatus = "VALID",
            latitude = 0.0,
            longitude = 0.0,
            trainType = "ICE",
            serverTime = 1_766_750_000_000L,
        )
        val (_, _, snap) = IcePortalDomain.toTelemetryAndAnchors(zeroCoords, null, 1_766_750_000_000L)
        assertNotNull(snap)
        assertFalse(snap.gpsValid)
        assertNull(snap.lat)
        assertNull(snap.lon)
        assertEquals(120.0 / 3.6, snap.speedMps!!, 0.001)
    }
}
