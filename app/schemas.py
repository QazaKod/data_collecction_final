"""Strict Pydantic v2 data contracts and API request/response schemas."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class CleanListingRecord(BaseModel):
    """Data contract validating every row stored in SQLite `clean_listings`."""

    model_config = ConfigDict(extra="ignore")

    source: str
    external_id: str
    url: str
    city: str
    district: str
    is_almaty: bool
    price_kzt: float = Field(ge=50_000, le=2_500_000)
    rooms: int = Field(ge=1, le=6)
    area_m2: float = Field(ge=12.0, le=350.0)
    price_per_m2: float = Field(ge=1_500.0)
    lat: float = Field(ge=40.5, le=55.5)
    lon: float = Field(ge=46.0, le=87.5)
    coord_precision: Literal["exact_gps", "district_centroid"]
    nearest_uni_short: str
    dist_nearest_uni_km: float = Field(ge=0.0, le=30.0)
    osrm_road_uni_km: Optional[float] = None
    osrm_drive_uni_min: Optional[float] = None
    commute_source: str
    student_transit_pass_kzt: Optional[float] = None
    est_utilities_winter_kzt: Optional[float] = None
    total_monthly_solo_winter_kzt: Optional[float] = None
    is_furnished: bool
    is_generated: Literal[False]

    @model_validator(mode="after")
    def validate_cross_field_invariants(self) -> "CleanListingRecord":
        if self.coord_precision == "district_centroid":
            if self.osrm_drive_uni_min is not None or self.osrm_road_uni_km is not None:
                raise ValueError("district_centroid rows must not carry OSRM routing metrics")
        if self.city != "Алматы":
            if (
                self.student_transit_pass_kzt is not None
                or self.est_utilities_winter_kzt is not None
                or self.total_monthly_solo_winter_kzt is not None
            ):
                raise ValueError("Almaty-only tariffs (AlTS/ONAY!) must be None outside Almaty")
        return self


class UniversityItem(BaseModel):
    short_name: str
    name: str
    city: str
    is_almaty: bool
    lat: float
    lon: float
    coord_source: str


class MetroStationItem(BaseModel):
    station: str
    station_en: str
    lat: float
    lon: float


class StipendPreset(BaseModel):
    id: str
    label: str
    amount_kzt: int
    source: str
    recommended_roommates: int


class HealthResponse(BaseModel):
    status: Literal["ok"]
    clean_listings_count: int
    almaty_listings_count: int
    sqlite_tables: list[str]
    model_version: str
    heldout_test_mae_kzt: Optional[float]
    heldout_test_mape_pct: Optional[float]
    oof_mae_kzt: float


class MetaResponse(BaseModel):
    universities: list[UniversityItem]
    almaty_metro: list[MetroStationItem]
    stipend_presets: list[StipendPreset]
    almaty_districts: list[str]
    cities: list[str]


class RecommendRequest(BaseModel):
    university_short: str = "KazNU"
    budget_per_person_kzt: float = Field(default=120_000, ge=20_000, le=2_500_000)
    roommates: int = Field(default=2, ge=1, le=4)
    max_dist_km: float = Field(default=5.0, ge=0.5, le=30.0)
    include_winter_total: bool = False
    furnished_only: bool = False
    exact_gps_only: bool = False
    active_only: bool = False
    sort_by: Literal["best_value", "nearest", "cheapest"] = "best_value"
    limit: int = Field(default=25, ge=1, le=100)


class ListingRecommendation(BaseModel):
    source: str
    external_id: str
    url: str
    city: str
    district: str
    title: str
    address_clean: str
    rooms: int
    area_m2: float
    price_kzt: float
    price_per_m2: float
    your_rent_kzt: float
    your_total_winter_kzt: Optional[float]
    est_utilities_winter_kzt: Optional[float]
    lat: float
    lon: float
    coord_precision: str
    dist_to_target_km: float
    nearest_uni_short: str
    osrm_drive_nearest_uni_min: Optional[float]
    nearest_metro: Optional[str]
    dist_metro_km: Optional[float]
    is_furnished: bool
    renovation_tier: str
    ml_fair_rent_kzt: float
    ml_q25_kzt: float
    ml_q75_kzt: float
    valuation_diff_pct: float
    valuation_label: Literal["underpriced", "fair", "overpriced"]
    listing_status: str = "unchecked"


class RecommendResponse(BaseModel):
    target_university: UniversityItem
    roommates: int
    budget_per_person_kzt: float
    include_winter_total: bool
    total_nearby_count: int
    eligible_count: int
    affordable_share_pct: float
    median_your_cost_kzt: Optional[float]
    items: list[ListingRecommendation]


class PredictRequest(BaseModel):
    city: str = "Алматы"
    district: str = "Бостандыкский"
    rooms: int = Field(default=2, ge=1, le=6)
    area_m2: float = Field(default=50.0, ge=12.0, le=350.0)
    dist_nearest_uni_km: float = Field(default=2.0, ge=0.05, le=30.0)
    floor: int = Field(default=3, ge=1, le=40)
    total_floors: int = Field(default=9, ge=1, le=45)
    is_furnished: bool = True
    has_internet: bool = True
    has_ac: bool = False
    roommates: int = Field(default=2, ge=1, le=4)


class PredictResponse(BaseModel):
    predicted_fair_rent_kzt: float
    q25_rent_kzt: float
    q75_rent_kzt: float
    rent_per_person_kzt: float
    is_almaty: bool
    est_utilities_winter_kzt: Optional[float]
    student_onay_pass_kzt: Optional[float]
    total_winter_per_person_kzt: Optional[float]
    tariff_note: str
