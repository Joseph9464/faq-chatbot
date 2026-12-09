"""Bounded aggregate queries over a separate, synthetic SQLite sales fixture."""

import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path


class UnsupportedAnalysis(ValueError):
    """The request does not match the supported analytical operations."""


HELP = (
    "The demo supports revenue, order count, units sold, and average order value. "
    "Group by month, region, or product, and optionally filter by 2024 or 2025 "
    "or by North, South, or West, or by Atlas, Harbor, or Summit."
)
APP_ID = 0x45414950
SCHEMA_VERSION = 1
INITIAL_SALES = (
    ("2024-01-11", "North", "Atlas", 5, 12000),
    ("2024-01-18", "South", "Harbor", 9, 6500),
    ("2024-02-05", "West", "Summit", 2, 21000),
    ("2024-03-19", "North", "Harbor", 10, 6500),
    ("2024-04-14", "South", "Atlas", 4, 12000),
    ("2024-05-04", "West", "Atlas", 8, 12000),
    ("2024-06-17", "North", "Summit", 3, 21000),
    ("2024-07-26", "South", "Harbor", 6, 6500),
    ("2024-08-03", "West", "Summit", 4, 21000),
    ("2024-09-20", "North", "Atlas", 7, 12000),
    ("2024-10-28", "South", "Summit", 5, 21000),
    ("2024-11-06", "West", "Harbor", 11, 6500),
    ("2025-01-08", "North", "Atlas", 8, 12000),
    ("2025-02-11", "South", "Summit", 6, 21000),
    ("2025-03-20", "West", "Harbor", 12, 6500),
    ("2025-04-16", "North", "Summit", 4, 21000),
    ("2025-05-05", "South", "Atlas", 9, 12000),
    ("2025-06-24", "West", "Atlas", 6, 12000),
    ("2025-07-23", "North", "Harbor", 15, 6500),
    ("2025-08-01", "South", "Harbor", 13, 6500),
    ("2025-09-14", "West", "Summit", 7, 21000),
    ("2025-10-22", "North", "Atlas", 10, 12000),
    ("2025-11-08", "South", "Summit", 5, 21000),
    ("2025-12-17", "West", "Atlas", 8, 12000),
)
COLUMNS = {"sold_on", "region", "product", "units", "unit_price_cents"}
FUNCTIONS = {"avg", "count", "round", "substr", "sum"}
METRICS = {
    "average_order_value": (
        re.compile(r"\b(?:average order value|average revenue per order|aov)\b"),
        "ROUND(AVG(units * unit_price_cents) / 100.0, 2)",
        "average_order_value_usd",
        "Average order value",
        "USD",
    ),
    "revenue": (
        re.compile(r"\b(?:revenue|sales value|turnover|sales)\b"),
        "ROUND(SUM(units * unit_price_cents) / 100.0, 2)",
        "revenue_usd",
        "Revenue",
        "USD",
    ),
    "orders": (
        re.compile(
            r"\b(?:(?:total|count|number of|how many)\s+(?:sales\s+)?orders?|order count)\b"
        ),
        "COUNT(sold_on)",
        "orders",
        "Order count",
        "orders",
    ),
    "units": (
        re.compile(r"\b(?:units sold|how many units|total units|quantity sold)\b"),
        "SUM(units)",
        "units_sold",
        "Units sold",
        "units",
    ),
}
GROUPS = {
    "month": (re.compile(r"\b(?:by month|per month|monthly)\b"), "substr(sold_on, 1, 7)"),
    "region": (re.compile(r"\b(?:by region|per region|each region|regional)\b"), "region"),
    "product": (re.compile(r"\b(?:by product|per product|each product)\b"), "product"),
}
RAW_STATEMENT = re.compile(
    r"\b(?:select\b.{0,160}\bfrom|drop\s+table|insert\s+into|delete\s+from|"
    r"update\s+\w+\s+set|alter\s+table|pragma|attach\s+database|create\s+table)\b|[;`]",
    re.IGNORECASE | re.DOTALL,
)
YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
REGION = re.compile(r"\b(north|south|west)\b")
PRODUCT = re.compile(r"\b(atlas|harbor|summit)\b")
SEGMENT = re.compile(r"\b(?:in|for|during|from)\s+(?:the\s+)?([a-z0-9][a-z0-9-]*)")
KNOWN_SCOPE = {
    "2024",
    "2025",
    "north",
    "south",
    "west",
    "atlas",
    "harbor",
    "summit",
    "each",
    "every",
    "all",
    "demo",
    "synthetic",
}
DATE_DETAIL = re.compile(
    r"\b(?:this year|last year|this month|last month|today|yesterday|quarter(?:ly)?|q[1-4])\b"
    r"|\b(?:in|for|during|from)\s+(?:"
    r"january|february|march|april|may|june|july|august|september|october|november|december)\b"
    r"|\b\d{4}-\d{2}(?:-\d{2})?\b"
)
UNSUPPORTED_SCOPE = re.compile(
    r"\b(?:since|between|after|before|excluding|outside|except|without|forecast|predict|compare|"
    r"east(?:ern)?|(?:north|south)(?:east|west)(?:ern)?|northern|southern|western)\b"
)


@dataclass(frozen=True)
class AnalysisIntent:
    metric: str
    group: str | None = None
    year: str | None = None
    region: str | None = None
    product: str | None = None

    @property
    def description(self) -> str:
        description = METRICS[self.metric][3]
        if self.group:
            description += f" by {self.group}"
        if self.year:
            description += f" in {self.year}"
        filters = [scope for scope in (self.region, self.product) if scope]
        if filters:
            description += " for " + " and ".join(filters)
        return description


def looks_like_sql_analysis(question: str) -> bool:
    lowered = question.lower().strip()
    if lowered.startswith(("/sql ", "sql:")) or "demo sales" in lowered:
        return True
    if re.search(r"\b(?:document|policy|manual|handbook|section|pdf|report)\b", lowered):
        return False
    if any(METRICS[key][0].search(lowered) for key in ("average_order_value", "orders", "units")):
        return True
    is_aggregate = re.search(
        r"\b(?:total|sum|average|calculate|how much|by|per|monthly)\b", lowered
    )
    return bool(is_aggregate and METRICS["revenue"][0].search(lowered))


def parse_analysis(question: str) -> AnalysisIntent:
    requested = re.sub(r"^\s*(?:/sql\s+|sql:\s*)", "", question.casefold()).strip()
    years = set(YEAR.findall(requested))
    regions = set(REGION.findall(requested))
    products = set(PRODUCT.findall(requested))
    groups = [name for name, (pattern, _) in GROUPS.items() if pattern.search(requested)]
    specific = [
        name
        for name in ("average_order_value", "orders", "units")
        if METRICS[name][0].search(requested)
    ]
    metric = (
        specific[0] if specific else "revenue" if METRICS["revenue"][0].search(requested) else None
    )
    if (
        not metric
        or RAW_STATEMENT.search(requested)
        or len(years) > 1
        or years - {"2024", "2025"}
        or len(regions) > 1
        or len(products) > 1
        or len(groups) > 1
        or len(specific) > 1
        or DATE_DETAIL.search(requested)
        or any(scope not in KNOWN_SCOPE for scope in SEGMENT.findall(requested))
        or UNSUPPORTED_SCOPE.search(requested)
    ):
        raise UnsupportedAnalysis(HELP)
    return AnalysisIntent(
        metric,
        next(iter(groups), None),
        next(iter(years), None),
        next(iter(regions), "").title() or None,
        next(iter(products), "").title() or None,
    )


def _authorize(
    action: int, first: str | None, second: str | None, database: str | None, view: str | None
) -> int:
    if action == sqlite3.SQLITE_SELECT:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ and first == "sales" and database == "main" and not view:
        if second in COLUMNS or second == "":
            return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and second in FUNCTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


class DemoSQL:
    """Initialize an owned fixture once. Workflow connections are restricted to reads."""

    def __init__(self, path: str | Path):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=5)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            app_id = connection.execute("PRAGMA application_id").fetchone()[0]
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if app_id == APP_ID and version == SCHEMA_VERSION:
                return
            if (
                app_id
                or version
                or connection.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone()
            ):
                raise ValueError("The SQL demo requires a dedicated, empty SQLite file.")
            connection.execute(
                "CREATE TABLE sales (sold_on TEXT NOT NULL, region TEXT NOT NULL, product TEXT NOT NULL, "
                "units INTEGER NOT NULL, unit_price_cents INTEGER NOT NULL) STRICT"
            )
            connection.executemany("INSERT INTO sales VALUES (?, ?, ?, ?, ?)", INITIAL_SALES)
            connection.execute(f"PRAGMA application_id = {APP_ID}")
            connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def analyze(self, intent: AnalysisIntent) -> dict:
        _, expression, column, _, units = METRICS[intent.metric]
        predicates = []
        parameters = []
        if intent.year:
            predicates.append("substr(sold_on, 1, 4) = ?")
            parameters.append(intent.year)
        if intent.region:
            predicates.append("region = ?")
            parameters.append(intent.region)
        if intent.product:
            predicates.append("product = ?")
            parameters.append(intent.product)
        condition = " WHERE " + " AND ".join(predicates) if predicates else ""
        columns = [column]
        if intent.group:
            _, dimension = GROUPS[intent.group]
            order = "1" if intent.group == "month" else "2 DESC, 1"
            statement = (
                f"SELECT {dimension}, {expression} FROM sales{condition} "
                f"GROUP BY {dimension} ORDER BY {order} LIMIT 64"
            )
            columns.insert(0, intent.group)
        else:
            statement = f"SELECT {expression} FROM sales{condition}"
        with closing(
            sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=1)
        ) as connection:
            connection.execute("PRAGMA query_only = ON")
            connection.execute("PRAGMA trusted_schema = OFF")
            if connection.execute("PRAGMA application_id").fetchone()[0] != APP_ID:
                raise sqlite3.DatabaseError("Unexpected demo database identity.")
            connection.set_authorizer(_authorize)
            remaining = 20

            def budget() -> int:
                nonlocal remaining
                remaining -= 1
                return int(remaining <= 0)

            connection.set_progress_handler(budget, 1000)
            rows = [list(row) for row in connection.execute(statement, parameters)]
        if not rows or rows[0][-1] is None:
            summary = "No matching sales were found in the demo database."
        elif intent.group:
            summary = f"{intent.description} returned {len(rows)} groups. Values are in {units}."
        elif units == "USD":
            summary = f"{intent.description} is ${rows[0][0]:,.2f}."
        else:
            summary = f"{intent.description} is {rows[0][0]:,} {units}."
        return {"analysis": summary, "columns": columns, "rows": rows, "units": units}
