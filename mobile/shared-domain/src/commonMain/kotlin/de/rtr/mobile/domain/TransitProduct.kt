package de.rtr.mobile.domain

enum class TransitProduct {
    ICE,
    IC,
    RE,
    RB,
    S,
    U,
    TRAM,
    BUS,
    FERRY,
}

object TransitProductHelper {
    private val U_RE = Regex("""^U\s?\d""")
    private val T_RE = Regex("""^T\s?\d""")
    private val X_RE = Regex("""^X\s?\d""")
    private val F_RE = Regex("""^F\s?\d""")
    private val S_RE = Regex("""^S\s?\d""")
    private val MULTI_SPACE_RE = Regex("""\s+""")
    private val KNOWN_BRAND_PREFIX_RE = Regex(
        """^(ICE|IC|EC|ECE|TGV|THA|RJX|RJ|NJ|EN|WB|FLX|EST|MEX|IRE|RE|RB|RS|TER|SN|IR|CNL|S|D)(\s|\d|$)""",
        RegexOption.IGNORE_CASE,
    )
    private val GENERIC_CAT_TOKENS = setOf("FV", "REG", "NV", "SPNV", "LR", "RAIL", "TRAIN")

    fun classifyTransitProduct(routeShort: String?, trainCat: String? = null): TransitProduct {
        val raw = routeShort?.trim()?.uppercase().orEmpty()
        val cat = trainCat?.trim()?.uppercase().orEmpty()

        if (
            raw.startsWith("ICE") || raw.startsWith("ECE") || raw.startsWith("TGV") ||
            raw.startsWith("THA") || raw.startsWith("EST") || raw.startsWith("RJ") ||
            raw.startsWith("ES") || raw.startsWith("WB") ||
            cat in setOf("ICE", "ECE", "TGV", "THA", "EST", "RJ", "RJX", "ES", "WB")
        ) {
            return TransitProduct.ICE
        }
        if (
            raw.startsWith("IC") || raw.startsWith("ECM") || raw.startsWith("EC") ||
            raw.startsWith("FLX") || raw.startsWith("NJ") || raw.startsWith("EN") ||
            raw.startsWith("BTE") || raw.startsWith("FV") || raw.startsWith("IRX") ||
            cat in setOf("IC", "ECM", "EC", "FLX", "NJ", "EN", "FV", "IRX")
        ) {
            return TransitProduct.IC
        }
        if (U_RE.containsMatchIn(raw) || raw == "U") return TransitProduct.U
        if (raw.startsWith("TRAM") || raw.startsWith("STR") || raw.startsWith("STB") || T_RE.containsMatchIn(raw)) {
            return TransitProduct.TRAM
        }
        if (raw.startsWith("BUS") || raw.startsWith("SEV") || raw.startsWith("SB") || X_RE.containsMatchIn(raw)) {
            return TransitProduct.BUS
        }
        if (raw.startsWith("FÄHRE") || raw.startsWith("FAHRE") || raw.startsWith("FERRY") || F_RE.containsMatchIn(raw)) {
            return TransitProduct.FERRY
        }
        if (S_RE.containsMatchIn(raw) || cat == "S") return TransitProduct.S
        if (
            raw.startsWith("RE") || raw.startsWith("IRE") || raw.startsWith("MEX") ||
            raw.startsWith("FEX") || raw.startsWith("RRX") || cat == "RE"
        ) {
            return TransitProduct.RE
        }
        return TransitProduct.RB
    }

    fun formatTrainLabel(routeShort: String?, trainCat: String? = null): String {
        val raw = routeShort.orEmpty().trim().replace(MULTI_SPACE_RE, " ")
        val cat = trainCat.orEmpty().trim()
        if (raw.isEmpty()) return cat
        val parts = raw.split(' ')
        if (parts.size >= 2) {
            val p0 = parts[0].uppercase()
            val p1 = parts[1].uppercase()
            if (p1 == p0 || (p1.startsWith(p0) && p1.length > p0.length && p1[p0.length].isLetterOrDigit())) {
                return parts.drop(1).joinToString(" ")
            }
        }
        if (cat.isEmpty()) return raw
        val rawUp = raw.uppercase()
        val catUp = cat.uppercase()
        if (rawUp == catUp || rawUp.startsWith("$catUp ") || rawUp.startsWith(catUp)) {
            return raw
        }
        if (catUp in GENERIC_CAT_TOKENS || KNOWN_BRAND_PREFIX_RE.containsMatchIn(raw)) {
            return raw
        }
        return "$cat $raw"
    }
}
