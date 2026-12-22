import json
from pathlib import Path


NOTEBOOK = Path(__file__).resolve().parents[2] / 'notebooks' / 'day6_nvidia.ipynb'


def test_day6_notebook_code_cells_are_valid_python():
    notebook = json.loads(NOTEBOOK.read_text())
    cells = [cell for cell in notebook['cells'] if cell['cell_type'] == 'code']

    assert cells
    for index, cell in enumerate(cells):
        source = ''.join(cell['source'])
        compile(source, f'{NOTEBOOK}#cell-{index}', 'exec')


def test_day6_notebook_keeps_serving_and_profile_runs_bounded():
    notebook = json.loads(NOTEBOOK.read_text())
    source = '\n'.join(''.join(cell.get('source', [])) for cell in notebook['cells'])
    server = ''.join(notebook['cells'][5]['source'])
    comparison = ''.join(notebook['cells'][9]['source'])

    assert "'--host', '127.0.0.1'" in source
    assert "'--port', '8000'" in source
    assert "'--label', label" in source
    assert "[('baseline', config, config_path), ('candidate', candidate_config, candidate_path)]" in comparison
    assert "'--diagnostic-only'" in source
    assert 'os.killpg(server.pid, signal.SIGTERM)' in source
    assert 'server.wait(timeout=20)' in source
    assert 'finally:' in server
    assert server.index('finally:') < server.index('os.killpg(server.pid, signal.SIGTERM)')
    assert server.index('finally:') < server.index('log.close()')
