import json
from types import SimpleNamespace

import pytest

from laya_gateway.day6.common import digest
from scripts.heldout_local import verify_freeze


def test_closed_freeze_rejects_even_the_correct_audit_hash(tmp_path):
    report = tmp_path / 'audit.json'
    report.write_text(json.dumps({'profile': 'local', 'ready_for_test': False}))
    args = SimpleNamespace(audit=report, approve_audit_sha256=digest(report))
    with pytest.raises(PermissionError, match='passing freeze report'):
        verify_freeze(args)


def test_wrong_audit_hash_is_rejected_before_reading_benchmark_inputs(tmp_path):
    report = tmp_path / 'audit.json'
    report.write_text(json.dumps({'profile': 'local', 'ready_for_test': True}))
    args = SimpleNamespace(audit=report, approve_audit_sha256='different')
    with pytest.raises(PermissionError, match='passing freeze report'):
        verify_freeze(args)
