"""SIRH simulé : soldes de congés, demandes d'absence et tickets RH (en mémoire)."""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from pathlib import Path


def easter(year: int) -> date:
    """Dimanche de Pâques (algorithme de Butcher)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    month = (h + l_ - 7 * m + 114) // 31
    day = (h + l_ - 7 * m + 114) % 31 + 1
    return date(year, month, day)


def french_public_holidays(year: int) -> set[date]:
    e = easter(year)
    fixed = [(1, 1), (5, 1), (5, 8), (7, 14), (8, 15), (11, 1), (11, 11), (12, 25)]
    return {date(year, m, d) for m, d in fixed} | {
        e + timedelta(days=1),  # lundi de Pâques
        e + timedelta(days=39),  # Ascension
        e + timedelta(days=50),  # lundi de Pentecôte
    }


def business_days(start: date, end: date) -> int:
    """Jours ouvrés entre deux dates incluses (hors week-ends et jours fériés français)."""
    holidays: set[date] = set()
    for year in range(start.year, end.year + 1):
        holidays |= french_public_holidays(year)
    n, day = 0, start
    while day <= end:
        if day.weekday() < 5 and day not in holidays:
            n += 1
        day += timedelta(days=1)
    return n


class HRISError(ValueError):
    """Erreur métier renvoyée à l'agent (et donc au salarié)."""


@dataclass
class Employee:
    id: str
    name: str
    email: str
    manager_email: str
    balances: dict[str, float]


@dataclass
class LeaveRequest:
    id: str
    employee_id: str
    leave_type: str
    start_date: str
    end_date: str
    days: int
    reason: str
    status: str = "en_attente_manager"


@dataclass
class Ticket:
    id: str
    employee_id: str
    category: str
    subject: str
    description: str
    status: str = "ouvert"


@dataclass
class HRIS:
    employees: dict[str, Employee]
    leave_requests: list[LeaveRequest] = field(default_factory=list)
    tickets: list[Ticket] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._lock = threading.Lock()

    @classmethod
    def from_json(cls, path: Path) -> HRIS:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        employees = {
            emp_id: Employee(id=emp_id, **data) for emp_id, data in raw["employees"].items()
        }
        return cls(employees=employees)

    def get_employee(self, employee_id: str) -> Employee:
        try:
            return self.employees[employee_id]
        except KeyError:
            raise HRISError(f"Salarié inconnu : {employee_id}") from None

    def pending_days(self, employee_id: str, leave_type: str) -> int:
        return sum(
            r.days
            for r in self.leave_requests
            if r.employee_id == employee_id
            and r.leave_type == leave_type
            and r.status == "en_attente_manager"
        )

    def balance(self, employee_id: str) -> dict[str, dict[str, float]]:
        emp = self.get_employee(employee_id)
        out = {}
        for leave_type, acquired in emp.balances.items():
            pending = self.pending_days(employee_id, leave_type)
            out[leave_type] = {
                "acquis": acquired,
                "en_attente": pending,
                "disponible": acquired - pending,
            }
        return out

    def submit_leave_request(
        self,
        employee_id: str,
        leave_type: str,
        start: date,
        end: date,
        reason: str,
        today: date,
    ) -> LeaveRequest:
        emp = self.get_employee(employee_id)
        if end < start:
            raise HRISError("La date de fin est antérieure à la date de début.")
        if start < today:
            raise HRISError("Impossible de poser un congé dans le passé.")
        days = business_days(start, end)
        if days == 0:
            raise HRISError("La période ne contient aucun jour ouvré.")
        with self._lock:
            if leave_type in emp.balances:
                available = emp.balances[leave_type] - self.pending_days(employee_id, leave_type)
                if days > available:
                    raise HRISError(
                        f"Solde {leave_type} insuffisant : {days} jour(s) demandé(s), "
                        f"{available:g} disponible(s)."
                    )
            req = LeaveRequest(
                id=f"DC-{len(self.leave_requests) + 1:04d}",
                employee_id=employee_id,
                leave_type=leave_type,
                start_date=start.isoformat(),
                end_date=end.isoformat(),
                days=days,
                reason=reason,
            )
            self.leave_requests.append(req)
        return req

    def create_ticket(
        self, employee_id: str, category: str, subject: str, description: str
    ) -> Ticket:
        self.get_employee(employee_id)
        with self._lock:
            ticket = Ticket(
                id=f"TK-{len(self.tickets) + 1:04d}",
                employee_id=employee_id,
                category=category,
                subject=subject,
                description=description,
            )
            self.tickets.append(ticket)
        return ticket


def to_dict(obj) -> dict:
    return asdict(obj)
