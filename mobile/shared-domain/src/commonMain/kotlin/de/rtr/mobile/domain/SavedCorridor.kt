package de.rtr.mobile.domain

import kotlinx.serialization.Serializable

@Serializable
data class SavedCorridor(
    val id: String,
    val label: String,
    val fromName: String,
    val toName: String,
    val mode: TicketMode = TicketMode.FLEX,
    val walkPace: WalkPace = WalkPace.NORMAL,
    val preset: StylePreset = StylePreset.BALANCED,
    val maxTransfers: Int? = null,
) {
    fun reversed(newId: String = "${id}_rev"): SavedCorridor = copy(
        id = newId,
        fromName = toName,
        toName = fromName,
    )

    companion object {
        fun buildId(fromName: String, toName: String): String {
            val f = StationUtils.normalizeStationFold(fromName.trim()).replace(Regex("""[^a-z0-9]+"""), "_")
            val t = StationUtils.normalizeStationFold(toName.trim()).replace(Regex("""[^a-z0-9]+"""), "_")
            return "corr_${f}_${t}".take(64)
        }
    }
}
