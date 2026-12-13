"""Ashby public job boards. Keep each observation attached to its employer URL."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date
from functools import lru_cache
import math
import re

import requests
from langchain_core.tools import tool
from pydantic import BaseModel
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BOARDS = ("ramp", "notion", "linear", "ashby")
FACTORS = {"1 YEAR": 1, "1 HOUR": 2080, "1 MONTH": 12}
ALIASES = {
    "nyc": "new york",
    "sf": "san francisco",
    "usa": "united states",
    "us": "united states",
    "united states of america": "united states",
}
TITLE_FAMILIES = [
    {"software engineer", "software developer", "software development engineer", "swe"},
    {"solutions engineer", "solution engineer", "solutions engineering"},
    {"account executive", "account exec"},
    {"data analyst", "data analytics analyst"},
]


def norm(s):
    return " ".join(re.findall(r"\w+", str(s).casefold()))


def place(s):
    return ALIASES.get(norm(s), norm(s))


def contains(text, phrase):
    return bool(phrase and f" {phrase} " in f" {text} ")


def title_choices(role, candidate):
    requested, variant = norm(role), norm(candidate)
    related = contains(variant, requested) or any(
        requested in family and variant in family for family in TITLE_FAMILIES
    )
    return list(dict.fromkeys([role, candidate.strip()])) if related else [role]


class Posting(BaseModel):
    url: str
    title: str
    company: str
    location: str
    published: date
    excerpt: str
    disclosed: bool
    annual_midpoint: float | None


def pay(job, currency):
    components = (job.get("compensation") or {}).get("summaryComponents") or []
    salaries = [
        c for c in components if c.get("compensationType") in {"Salary", "Hourly"}
    ]
    for c in salaries:
        lo, hi = c.get("minValue"), c.get("maxValue")
        factor = FACTORS.get(c.get("interval"))
        if (
            factor
            and c.get("currencyCode") == currency
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in (lo, hi))
            and 0 < lo <= hi
        ):
            return True, (lo + hi) * factor / 2
    return bool(salaries), None


@lru_cache(maxsize=32)
def board(name, as_of):
    # Cache only successful fetches for this process and observation date.
    with requests.Session() as session:
        retries = Retry(
            total=2,
            backoff_factor=0.4,
            status_forcelist=[429, 500, 502, 503, 504],
            respect_retry_after_header=False,
        )
        session.mount("https://", HTTPAdapter(max_retries=retries))
        response = session.get(
            f"https://api.ashbyhq.com/posting-api/job-board/{name}",
            params={"includeCompensation": "true"},
            timeout=(12, 40),
        )
        response.raise_for_status()
        rows = response.json()["jobs"]
        if not isinstance(rows, list):
            raise ValueError("Invalid jobs list")
        return rows


def search(variants, location, days, currency, as_of, seniority="", workplace=""):
    records, warnings = {}, []

    def fetch(name):
        try:
            return name, board(name, as_of), None
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            return name, [], f"{name}: {type(exc).__name__}"

    with ThreadPoolExecutor(max_workers=4) as pool:
        for company, jobs, error in pool.map(fetch, BOARDS):
            if error:
                warnings.append(error)
            for j in jobs:
                if (
                    not isinstance(j, dict)
                    or not j.get("isListed")
                    or not j.get("jobUrl")
                ):
                    continue
                title = norm(j.get("title", ""))
                if not any(contains(title, norm(v)) for v in variants):
                    continue
                if seniority and not contains(title, norm(seniority)):
                    continue
                if workplace and norm(j.get("workplaceType")) != norm(workplace):
                    continue
                locations = [j, *(j.get("secondaryLocations") or [])]
                labels = []
                for loc in locations:
                    address = loc.get("address") or {}
                    address = address.get("postalAddress", address)
                    labels.extend(
                        [
                            loc.get("location", ""),
                            *[
                                address.get(k, "")
                                for k in (
                                    "addressLocality",
                                    "addressRegion",
                                    "addressCountry",
                                )
                            ],
                        ]
                    )
                if not any(contains(place(v), place(location)) for v in labels if v):
                    continue
                try:
                    day = date.fromisoformat(j["publishedAt"][:10])
                except (TypeError, ValueError, KeyError):
                    continue
                if not 0 <= (date.fromisoformat(as_of) - day).days <= days:
                    continue
                disclosed, midpoint = pay(j, currency)
                row = Posting(
                    url=j["jobUrl"],
                    title=j["title"].strip(),
                    company=company,
                    location=" | ".join(
                        dict.fromkeys(l.get("location", "") for l in locations)
                    ),
                    published=day,
                    excerpt=(j.get("descriptionPlain") or "")[:12000],
                    disclosed=disclosed,
                    annual_midpoint=midpoint,
                )
                records[row.url] = row.model_dump(mode="json")
    return list(records.values()), warnings


def make_tool(state):
    @tool
    def search_jobs(title_variant: str):
        """Fetch matching public postings. Choose a precise alternate title for the requested role or repeat its title."""
        role = state["role"]
        titles = title_choices(role, title_variant)
        rows, errors = search(
            titles,
            state["location"],
            state["days"],
            state["currency"],
            state["as_of"],
            state.get("seniority", ""),
            state.get("workplace", ""),
        )
        return {
            "postings": rows,
            "errors": errors,
            "titles": list(dict.fromkeys(titles)),
        }

    return search_jobs
