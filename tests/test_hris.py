from datetime import date

import pytest

from hr_assistant.hris import HRIS, Employee, HRISError, business_days, easter


def make_hris() -> HRIS:
    return HRIS({"E1": Employee("E1", "Test", "t@x.fr", "m@x.fr", {"CP": 5.0, "RTT": 1.0})})


def test_easter():
    assert easter(2027) == date(2027, 3, 28)


def test_business_days_skip_weekends_and_holidays():
    # Du lundi 21 au vendredi 25 décembre 2026 : Noël est férié.
    assert business_days(date(2026, 12, 21), date(2026, 12, 25)) == 4
    # Lundi de Pâques 2027 (29 mars) exclu.
    assert business_days(date(2027, 3, 29), date(2027, 4, 2)) == 4


def test_leave_request_and_pending_balance():
    hris = make_hris()
    today = date(2026, 12, 2)
    req = hris.submit_leave_request("E1", "CP", date(2026, 12, 14), date(2026, 12, 16), "", today)
    assert req.id == "DC-0001" and req.days == 3
    assert hris.balance("E1")["CP"] == {"acquis": 5.0, "en_attente": 3, "disponible": 2.0}
    with pytest.raises(HRISError, match="insuffisant"):
        hris.submit_leave_request("E1", "CP", date(2026, 12, 21), date(2026, 12, 23), "", today)


@pytest.mark.parametrize(
    ("start", "end", "msg"),
    [
        (date(2026, 12, 10), date(2026, 12, 9), "antérieure"),
        (date(2026, 11, 30), date(2026, 12, 1), "passé"),
        (date(2026, 12, 5), date(2026, 12, 6), "aucun jour ouvré"),
    ],
)
def test_leave_request_validation(start, end, msg):
    with pytest.raises(HRISError, match=msg):
        make_hris().submit_leave_request("E1", "CP", start, end, "", date(2026, 12, 2))


def test_unpaid_leave_has_no_balance_check():
    req = make_hris().submit_leave_request(
        "E1", "sans_solde", date(2027, 1, 4), date(2027, 1, 29), "", date(2026, 12, 2)
    )
    assert req.days == 20


def test_unknown_employee():
    with pytest.raises(HRISError):
        make_hris().balance("E999")
