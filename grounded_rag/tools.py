import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from datetime import date

from . import config

ICD10 = {
    "E11.9": "Type 2 diabetes mellitus without complications",
    "E11.65": "Type 2 diabetes mellitus with hyperglycemia",
    "E11.22": "Type 2 diabetes mellitus with diabetic chronic kidney disease",
    "E11.40": "Type 2 diabetes mellitus with diabetic neuropathy, unspecified",
    "N18.31": "Chronic kidney disease, stage 3a",
    "I10": "Essential (primary) hypertension",
    "J44.1": "Chronic obstructive pulmonary disease with (acute) exacerbation",
    "J44.9": "Chronic obstructive pulmonary disease, unspecified",
    "I50.22": "Chronic systolic (congestive) heart failure",
    "I50.9": "Heart failure, unspecified",
    "I25.2": "Old myocardial infarction",
    "E78.5": "Hyperlipidemia, unspecified",
    "F33.1": "Major depressive disorder, recurrent, moderate",
    "E66.9": "Obesity, unspecified",
    "E66.01": "Morbid (severe) obesity due to excess calories",
    "Z68.41": "Body mass index (BMI) 40.0-44.9, adult",
    "G47.33": "Obstructive sleep apnea (adult) (pediatric)",
}

MEMBERS = {
    "NW-1001": {"plan": "Northwind Medicare Advantage", "enrolled_from": "2026-03-15", "enrolled_to": None},
    "NW-1002": {"plan": "Northwind Medicare Advantage", "enrolled_from": "2025-01-01", "enrolled_to": "2026-01-31"},
    "NW-1003": {"plan": "Northwind Medicare Advantage", "enrolled_from": "2024-06-01", "enrolled_to": None},
}


def icd10_lookup(code_or_term: str):
    key = code_or_term.strip().upper()
    if key in ICD10:
        return {"found": True, "code": key, "description": ICD10[key]}
    term = code_or_term.strip().lower()
    matches = [{"code": c, "description": d} for c, d in ICD10.items() if term in d.lower()]
    return {"found": bool(matches), "query": code_or_term, "matches": matches[:5]}


def check_eligibility(member_id: str, date_of_service: str):
    member = MEMBERS.get(member_id.strip().upper())
    if member is None:
        return {"found": False, "member_id": member_id, "eligible": False, "reason": "Unknown member identifier"}
    service = date.fromisoformat(date_of_service)
    start = date.fromisoformat(member["enrolled_from"])
    end = date.fromisoformat(member["enrolled_to"]) if member["enrolled_to"] else None
    eligible = start <= service and (end is None or service <= end)
    reason = "Enrolled on date of service" if eligible else "Date of service is outside the enrolment period"
    return {"found": True, "member_id": member_id, "plan": member["plan"], "eligible": eligible,
            "enrolled_from": member["enrolled_from"], "enrolled_to": member["enrolled_to"], "reason": reason}


REGISTRY = {"icd10_lookup": icd10_lookup, "check_eligibility": check_eligibility}

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "icd10_lookup",
            "description": "Look up an ICD-10-CM code to get its official description, or search descriptions by a term. Use it to verify every diagnosis code you mention.",
            "parameters": {
                "type": "object",
                "properties": {"code_or_term": {"type": "string", "description": "An ICD-10-CM code such as E11.65, or a search term such as 'heart failure'"}},
                "required": ["code_or_term"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_eligibility",
            "description": "Check whether a Northwind member was enrolled on a given date of service.",
            "parameters": {
                "type": "object",
                "properties": {
                    "member_id": {"type": "string", "description": "Member identifier such as NW-1001"},
                    "date_of_service": {"type": "string", "description": "ISO date, for example 2026-03-10"},
                },
                "required": ["member_id", "date_of_service"],
            },
        },
    },
]


def run_tool(name, arguments):
    function = REGISTRY.get(name)
    if function is None:
        return {"error": f"Unknown tool '{name}'"}
    if config.FAULT_INJECT == "tool_timeout":
        slow = function
        function = lambda **kwargs: (time.sleep(config.TOOL_TIMEOUT_S + 3), slow(**kwargs))[1]
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(function, **arguments)
    try:
        return future.result(timeout=config.TOOL_TIMEOUT_S)
    except FutureTimeout:
        return {"error": f"Tool '{name}' timed out after {config.TOOL_TIMEOUT_S}s"}
    except (TypeError, ValueError) as error:
        return {"error": f"Tool '{name}' rejected arguments {arguments}: {error}"}
    finally:
        executor.shutdown(wait=False)
