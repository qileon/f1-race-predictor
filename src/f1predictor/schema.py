"""Column definitions of the race table (one row per driver per race).

Pre-race columns are known before the race starts. Post-race columns are
results and must never be visible to a predictor for the race they describe.
"""

PRE_RACE_COLUMNS = [
    "season",
    "round",
    "race_name",
    "circuit_id",
    "date",
    "driver_id",
    "driver_birth_date",
    "constructor_id",
    "grid_position",
    "qualifying_position",
    "qualifying_time",
]

POST_RACE_COLUMNS = ["finish_position", "status", "points"]

RACE_TABLE_COLUMNS = PRE_RACE_COLUMNS + POST_RACE_COLUMNS

# pandas dtypes of the race table. qualifying_position is nullable because a
# driver can have no qualifying result; qualifying_time (seconds) is NaN when he
# set no time.
RACE_TABLE_DTYPES = {
    "season": "int64",
    "round": "int64",
    "race_name": "string",
    "circuit_id": "string",
    "date": "datetime64[ns]",
    "driver_id": "string",
    "driver_birth_date": "datetime64[ns]",
    "constructor_id": "string",
    "grid_position": "int64",
    "qualifying_position": "Int64",
    "qualifying_time": "float64",
    "finish_position": "int64",
    "status": "string",
    "points": "float64",
}
