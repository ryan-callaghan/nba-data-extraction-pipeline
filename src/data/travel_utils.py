from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd

# Practical franchise-home coordinate lookup for approximate travel burden features.
# These are stable franchise-level proxies, not exact historical arena coordinates.
# When historical franchise detail is messy, this module prefers an honest recent
# home-city approximation over pretending to have exact arena-level travel data.
CANONICAL_TEAM_COORDS: Final[dict[str, tuple[float, float]]] = {
    "atlanta_hawks": (33.7573, -84.3963),
    "boston_celtics": (42.3662, -71.0621),
    "brooklyn_nets": (40.6826, -73.9754),
    "charlotte_hornets": (35.2251, -80.8392),
    "chicago_bulls": (41.8807, -87.6742),
    "cleveland_cavaliers": (41.4966, -81.6882),
    "dallas_mavericks": (32.7905, -96.8103),
    "denver_nuggets": (39.7487, -105.0077),
    "detroit_pistons": (42.3410, -83.0551),
    "golden_state_warriors": (37.7680, -122.3877),
    "houston_rockets": (29.7508, -95.3621),
    "indiana_pacers": (39.7639, -86.1555),
    "la_clippers": (34.0430, -118.2673),
    "la_lakers": (34.0430, -118.2673),
    "memphis_grizzlies": (35.1382, -90.0506),
    "miami_heat": (25.7814, -80.1870),
    "milwaukee_bucks": (43.0451, -87.9172),
    "minnesota_timberwolves": (44.9795, -93.2760),
    "new_orleans_pelicans": (29.9490, -90.0821),
    "new_york_knicks": (40.7505, -73.9934),
    "oklahoma_city_thunder": (35.4634, -97.5151),
    "orlando_magic": (28.5392, -81.3839),
    "philadelphia_76ers": (39.9012, -75.1720),
    "phoenix_suns": (33.4457, -112.0712),
    "portland_trail_blazers": (45.5316, -122.6668),
    "sacramento_kings": (38.5802, -121.4997),
    "san_antonio_spurs": (29.4270, -98.4375),
    "toronto_raptors": (43.6435, -79.3791),
    "utah_jazz": (40.7683, -111.9011),
    "washington_wizards": (38.8981, -77.0209),
    "seattle_supersonics": (47.6220, -122.3540),
    "vancouver_grizzlies": (49.2777, -123.1088),
    "buffalo_braves": (42.8800, -78.8789),
    "san_diego_clippers": (32.7076, -117.1570),
    "new_jersey_nets": (40.7335, -74.1711),
    "kansas_city_kings": (39.0975, -94.5796),
    "cincinnati_royals": (39.1031, -84.5120),
    "rochester_royals": (43.1610, -77.6109),
    "baltimore_bullets": (39.2841, -76.6215),
    "capital_bullets": (38.8981, -77.0209),
    "washington_bullets": (38.8981, -77.0209),
    "new_orleans_jazz": (29.9490, -90.0821),
    "new_orleans_hornets": (29.9490, -90.0821),
    "charlotte_bobcats": (35.2251, -80.8392),
    "st_louis_hawks": (38.6286, -90.2026),
    "tri_cities_blackhawks": (41.5151, -90.5787),
    "fort_wayne_pistons": (41.0793, -85.1394),
    "minneapolis_lakers": (44.9795, -93.2760),
    "philadelphia_warriors": (39.9012, -75.1720),
    "san_francisco_warriors": (37.7680, -122.3877),
    "syracuse_nationals": (43.0481, -76.1474),
    "dallas_chaparrals": (32.7905, -96.8103),
    "texas_chaparrals": (32.7905, -96.8103),
}

ABBREVIATION_ALIASES: Final[dict[str, str]] = {
    "ATL": "atlanta_hawks",
    "STL": "st_louis_hawks",
    "TRI": "tri_cities_blackhawks",
    "BOS": "boston_celtics",
    "BKN": "brooklyn_nets",
    "BRK": "brooklyn_nets",
    "NJN": "new_jersey_nets",
    "CHA": "charlotte_hornets",
    "CHH": "charlotte_hornets",
    "CHO": "charlotte_hornets",
    "CHB": "charlotte_hornets",
    "CHI": "chicago_bulls",
    "CLE": "cleveland_cavaliers",
    "DAL": "dallas_mavericks",
    "DLC": "dallas_chaparrals",
    "TEX": "texas_chaparrals",
    "DEN": "denver_nuggets",
    "DET": "detroit_pistons",
    "FTW": "fort_wayne_pistons",
    "GSW": "golden_state_warriors",
    "GS": "golden_state_warriors",
    "PHW": "philadelphia_warriors",
    "SFW": "san_francisco_warriors",
    "HOU": "houston_rockets",
    "IND": "indiana_pacers",
    "LAC": "la_clippers",
    "SDC": "san_diego_clippers",
    "SDR": "san_diego_clippers",
    "BUF": "buffalo_braves",
    "LAL": "la_lakers",
    "MNL": "minneapolis_lakers",
    "MEM": "memphis_grizzlies",
    "VAN": "vancouver_grizzlies",
    "MIA": "miami_heat",
    "MIL": "milwaukee_bucks",
    "MIN": "minnesota_timberwolves",
    "NOP": "new_orleans_pelicans",
    "NOH": "new_orleans_hornets",
    "NOK": "new_orleans_hornets",
    "NOJ": "new_orleans_jazz",
    "NYK": "new_york_knicks",
    "OKC": "oklahoma_city_thunder",
    "SEA": "seattle_supersonics",
    "ORL": "orlando_magic",
    "PHI": "philadelphia_76ers",
    "SYR": "syracuse_nationals",
    "PHX": "phoenix_suns",
    "PHO": "phoenix_suns",
    "POR": "portland_trail_blazers",
    "SAC": "sacramento_kings",
    "ROC": "rochester_royals",
    "CIN": "cincinnati_royals",
    "KCK": "kansas_city_kings",
    "KCO": "kansas_city_kings",
    "KCKO": "kansas_city_kings",
    "SAS": "san_antonio_spurs",
    "SA": "san_antonio_spurs",
    "TOR": "toronto_raptors",
    "UTA": "utah_jazz",
    "UTH": "utah_jazz",
    "NOO": "new_orleans_jazz",
    "WAS": "washington_wizards",
    "WSB": "washington_bullets",
    "CAP": "capital_bullets",
    "BAL": "baltimore_bullets",
    "BLB": "baltimore_bullets",
}

NAME_ALIASES: Final[dict[str, str]] = {
    "atlanta hawks": "atlanta_hawks",
    "st. louis hawks": "st_louis_hawks",
    "st louis hawks": "st_louis_hawks",
    "tri-cities blackhawks": "tri_cities_blackhawks",
    "tri cities blackhawks": "tri_cities_blackhawks",
    "boston celtics": "boston_celtics",
    "brooklyn nets": "brooklyn_nets",
    "new jersey nets": "new_jersey_nets",
    "charlotte hornets": "charlotte_hornets",
    "charlotte bobcats": "charlotte_bobcats",
    "chicago bulls": "chicago_bulls",
    "cleveland cavaliers": "cleveland_cavaliers",
    "dallas mavericks": "dallas_mavericks",
    "dallas chaparrals": "dallas_chaparrals",
    "texas chaparrals": "texas_chaparrals",
    "denver nuggets": "denver_nuggets",
    "detroit pistons": "detroit_pistons",
    "fort wayne pistons": "fort_wayne_pistons",
    "golden state warriors": "golden_state_warriors",
    "philadelphia warriors": "philadelphia_warriors",
    "san francisco warriors": "san_francisco_warriors",
    "houston rockets": "houston_rockets",
    "indiana pacers": "indiana_pacers",
    "los angeles clippers": "la_clippers",
    "san diego clippers": "san_diego_clippers",
    "buffalo braves": "buffalo_braves",
    "los angeles lakers": "la_lakers",
    "minneapolis lakers": "minneapolis_lakers",
    "memphis grizzlies": "memphis_grizzlies",
    "vancouver grizzlies": "vancouver_grizzlies",
    "miami heat": "miami_heat",
    "milwaukee bucks": "milwaukee_bucks",
    "minnesota timberwolves": "minnesota_timberwolves",
    "new orleans pelicans": "new_orleans_pelicans",
    "new orleans hornets": "new_orleans_hornets",
    "new orleans/oklahoma city hornets": "new_orleans_hornets",
    "new orleans-oklahoma city hornets": "new_orleans_hornets",
    "new orleans jazz": "new_orleans_jazz",
    "new york knicks": "new_york_knicks",
    "oklahoma city thunder": "oklahoma_city_thunder",
    "seattle supersonics": "seattle_supersonics",
    "orlando magic": "orlando_magic",
    "philadelphia 76ers": "philadelphia_76ers",
    "philadelphia sixers": "philadelphia_76ers",
    "syracuse nationals": "syracuse_nationals",
    "phoenix suns": "phoenix_suns",
    "portland trail blazers": "portland_trail_blazers",
    "portland trailblazers": "portland_trail_blazers",
    "sacramento kings": "sacramento_kings",
    "kansas city kings": "kansas_city_kings",
    "kansas city-omaha kings": "kansas_city_kings",
    "kansas city omaha kings": "kansas_city_kings",
    "cincinnati royals": "cincinnati_royals",
    "rochester royals": "rochester_royals",
    "san antonio spurs": "san_antonio_spurs",
    "toronto raptors": "toronto_raptors",
    "utah jazz": "utah_jazz",
    "washington wizards": "washington_wizards",
    "washington bullets": "washington_bullets",
    "capital bullets": "capital_bullets",
    "baltimore bullets": "baltimore_bullets",
}


def normalize_team_name(team_name: object) -> str | None:
    """Normalize historical team names for franchise alias lookup."""
    if pd.isna(team_name):
        return None

    normalized = str(team_name).strip().lower()
    if not normalized:
        return None

    normalized = normalized.replace(".", "").replace("-", " ").replace("/", " / ")
    return " ".join(normalized.split())


def normalize_team_abbreviation(team_abbreviation: object) -> str | None:
    """Normalize abbreviation strings before alias lookup."""
    if pd.isna(team_abbreviation):
        return None

    normalized = str(team_abbreviation).strip().upper()
    return normalized or None


def resolve_canonical_team_key(
    team_abbreviation: object,
    team_name: object | None = None,
) -> str | None:
    """
    Resolve historical abbreviations and names to a canonical franchise key.

    The lookup is intentionally pragmatic. It uses stable franchise aliases and
    recent home-city coordinates rather than trying to reconstruct exact historical
    arena moves for every season in the dataset.
    """
    normalized_abbreviation = normalize_team_abbreviation(team_abbreviation)
    if normalized_abbreviation and normalized_abbreviation in ABBREVIATION_ALIASES:
        return ABBREVIATION_ALIASES[normalized_abbreviation]

    normalized_name = normalize_team_name(team_name)
    if normalized_name and normalized_name in NAME_ALIASES:
        return NAME_ALIASES[normalized_name]

    return None


def get_team_home_coordinates(
    team_abbreviation: object,
    team_name: object | None = None,
) -> tuple[float, float] | tuple[None, None]:
    """Return approximate franchise home coordinates from abbreviation/name aliases."""
    canonical_key = resolve_canonical_team_key(team_abbreviation, team_name)
    if canonical_key and canonical_key in CANONICAL_TEAM_COORDS:
        return CANONICAL_TEAM_COORDS[canonical_key]
    return (None, None)


def haversine_miles(
    lat1: float | int | None,
    lon1: float | int | None,
    lat2: float | int | None,
    lon2: float | int | None,
) -> float:
    """Compute geodesic distance in miles between two latitude/longitude points."""
    if any(pd.isna(value) for value in (lat1, lon1, lat2, lon2)):
        return float("nan")

    earth_radius_miles = 3958.7613
    lat1_rad = np.radians(float(lat1))
    lon1_rad = np.radians(float(lon1))
    lat2_rad = np.radians(float(lat2))
    lon2_rad = np.radians(float(lon2))

    delta_lat = lat2_rad - lat1_rad
    delta_lon = lon2_rad - lon1_rad
    a = (
        np.sin(delta_lat / 2.0) ** 2
        + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(delta_lon / 2.0) ** 2
    )
    c = 2.0 * np.arcsin(np.sqrt(a))
    return float(earth_radius_miles * c)
