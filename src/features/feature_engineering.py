import pandas as pd


REGRESSION_CORE_FEATURES = [
    # Numeric & Calendar
    "LeadTime",
    "ArrivalDateYear",
    "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "TotalOfSpecialRequests",
    # Categorical 
    "ArrivalDateMonth",
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "ReservedRoomType",
    "DepositType",
    "Agent",
    "CustomerType",
]

REGRESSION_ENGINEERED_FEATURES = [
    "TotalNights",
    "TotalGuests",
    "WeekendNightRatio",
    "HasChildrenOrBabies",
]

CLUSTERING_CORE_FEATURES = [
    "ADR",
    "LeadTime",
    "Adults",
    "MarketSegment",
    "ReservedRoomType",
]

CLUSTERING_ENGINEERED_FEATURES = [
    "TotalNights",
    "HasSpecialRequests",
    "HasChildrenOrBabies"
]

REGRESSION_SPARSE_CANDIDATES = [ #not really useful, mostly 0
    "Babies",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "RequiredCarParkingSpaces",
]

REGRESSION_LEAKAGE_DROP = [ #post booking outcomes (future leakage), not known at booking time
    "IsCanceled",
    "AssignedRoomType",
    "BookingChanges",
    "DaysInWaitingList",
    "ReservationStatus",
    "ReservationStatusYear",
    "ReservationStatusMonth",
    "ReservationStatusDay",
]

def add_booking_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

    if "Babies" in data.columns:
        Babies = data["Babies"]
    else:
        Babies = pd.Series(0, index=data.index)

    data["TotalNights"] = data["StaysInWeekendNights"] + data["StaysInWeekNights"]
    data["TotalGuests"] = data["Adults"] + data["Children"] + Babies
    data["WeekendNightRatio"] = data["StaysInWeekendNights"] / (data["TotalNights"] + 1e-6)
    data["HasChildrenOrBabies"] = ((data["Children"] > 0) | (Babies > 0)).astype(int)

    if {"ReservedRoomType", "AssignedRoomType"}.issubset(data.columns):
        data["RoomChanged"] = (
            data["ReservedRoomType"].astype(str).str.strip()
            != data["AssignedRoomType"].astype(str).str.strip()
        ).astype(int)
    else:
        data["RoomChanged"] = 0

    if "TotalOfSpecialRequests" in data.columns:
        data["HasSpecialRequests"] = (data["TotalOfSpecialRequests"] > 0).astype(int)

    return data


def get_regression_features(include_sparse: bool = False, include_engineered: bool = True) -> list[str]:
    
    #Returns the exact list of columns to feed into the regression ColumnTransformer.
    
    features = list(REGRESSION_CORE_FEATURES)

    if include_sparse:
        features.extend(REGRESSION_SPARSE_CANDIDATES)

    if include_engineered:
        features.extend(REGRESSION_ENGINEERED_FEATURES)

    return features


def get_clustering_features(include_engineered: bool = True) -> list[str]:
    features = list(CLUSTERING_CORE_FEATURES)

    if include_engineered:
        features.extend(CLUSTERING_ENGINEERED_FEATURES)

    return features

