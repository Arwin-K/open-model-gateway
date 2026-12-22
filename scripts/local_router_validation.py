"""Join local validation decisions to frozen, independently scored generator results."""
import argparse
import json
from pathlib import Path

LOCAL = ('small', 'medium')
CLASSIFIED = {'correct', 'incorrect', 'parse_error'}


def read_lines(path):
    with path.open() as stream:
        yield from (json.loads(line) for line in stream if line.strip())


def report(manifest, generation, decision_files, *, run_id, rescores=()):
    from laya_gateway.day6.common import digest
    from laya_gateway.day6.uncertainty import paired_difference
    from laya_gateway.evaluation.manifest import load
    from laya_gateway.evaluation.records import Result
    from laya_gateway.routing.calibration import BinaryObservation, binary_report
    from laya_gateway.routing.comparison import baselines, compare, merge_selections

    prompts = load(manifest, 'validation')
    known = {p.prompt_id: p for p in prompts}
    observed = {}
    fingerprints = {tier: set() for tier in LOCAL}
    digests = {str(path): digest(path) for path in (manifest, *generation, *decision_files, *rescores)}
    corrections = {}
    for path in rescores:
        data = json.loads(path.read_text())
        key = (data['source_result_sha256'], data['source_prompt_id'])
        if key in corrections:
            raise ValueError('duplicate correction for a saved generation run and prompt')
        corrections[key] = data
    for path in generation:
        for row in read_lines(path):
            result = Result.model_validate(row)
            if result.split != 'validation' or result.execution != 'real' or result.tier not in LOCAL:
                raise ValueError('generation inputs must be real local validation results')
            correction = corrections.pop((digests[str(path)], result.prompt_id), None)
            if correction:
                original = correction['original_saved_classification']
                if {k: getattr(result, k) for k in original} != original:
                    raise ValueError('rescore source classification differs from the saved result')
                result = result.model_copy(update=correction['corrected_classification'])
            if result.outcome not in CLASSIFIED:
                continue
            key = (result.prompt_id, result.tier)
            prompt = known.get(result.prompt_id)
            if (key in observed or prompt is None or result.task != prompt.task
                    or result.template_fingerprint != prompt.template_fingerprint
                    or result.dataset_revision != prompt.dataset_revision):
                raise ValueError(f'incompatible or duplicate classified result for {key!r}')
            fingerprints[result.tier].add((result.model, result.model_revision, result.settings_fingerprint))
            observed[key] = result
    if corrections or any(len(values) != 1 for values in fingerprints.values()) or len(observed) != 2 * len(prompts):
        raise ValueError('both local tiers require one compatible classified result for every validation prompt')
    decisions = [row for path in decision_files for row in read_lines(path)]
    if any(row.get('split') != 'validation' or row.get('prompt_id') not in known for row in decisions):
        raise ValueError('decision inputs must use the frozen validation prompt IDs')
    selections = merge_selections(baselines(prompts, tiers=LOCAL), decisions)
    names = {row['policy'] for row in decisions if row['status'] == 'error'}
    scored = compare(prompts, list(observed.values()), selections, policy_names=names)
    medium = {p.prompt_id: observed[(p.prompt_id, 'medium')].outcome == 'correct' for p in prompts}
    groups = {p.prompt_id: p.group_id for p in prompts}
    chosen = {(s.policy, s.prompt_id): s.tier for s in selections}
    for policy in scored:
        paired = {}
        for prompt_id in known:
            result = observed.get((prompt_id, chosen.get((policy['policy'], prompt_id))))
            paired[prompt_id] = bool(result and result.outcome == 'correct')
        policy['versus_always_medium'] = paired_difference(
            medium, paired, groups=groups, repetitions=2000, seed=17)

    calibration = {}
    for policy in ('nemotron-decision', 'laya-choice', 'success-cascade'):
        rows = [r for r in decisions if r['status'] == 'selected' and r['selection']['policy'] == policy]
        if not rows:
            continue
        if policy == 'success-cascade':
            for tier in LOCAL:
                samples = []
                for row in rows:
                    result = observed[(row['prompt_id'], tier)]
                    if result.outcome in {'correct', 'incorrect'} and tier in row['probabilities']:
                        samples.append(BinaryObservation(row['probabilities'][tier], result.outcome == 'correct',
                                                         f'{tier} answer scores correct'))
                if samples:
                    calibration[f'{policy}/{tier}'] = binary_report(samples, expected=len(prompts))
        else:
            samples = []
            for row in rows:
                selected = row['selection']['tier']
                best = next((tier for tier in LOCAL if observed[(row['prompt_id'], tier)].outcome == 'correct'), None)
                if best and selected in row['probabilities']:
                    samples.append(BinaryObservation(row['probabilities'][selected], selected == best,
                                                     'top choice matches the cheapest successful local tier'))
            if samples:
                calibration[policy] = binary_report(samples, expected=len(prompts))

    return {'run_id':run_id, 'split':'validation', 'origin':'offline replay of observed decisions and generation',
            'input_sha256':digests,
            'generator_identities':{tier: list(next(iter(values))) for tier, values in fingerprints.items()},
            'policies':scored, 'calibration':calibration}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--generation', type=Path, action='append')
    parser.add_argument('--decisions', type=Path, action='append')
    parser.add_argument('--rescore', type=Path, action='append', default=[])
    parser.add_argument('--run-id')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--figure-from-report', type=Path, help='render an existing report to the output PNG')
    args = parser.parse_args()
    if args.figure_from_report:
        write_figure(json.loads(args.figure_from_report.read_text()), args.output)
    else:
        if not all((args.manifest, args.generation, args.decisions, args.run_id)):
            parser.error('reporting requires --manifest, --generation, --decisions, and --run-id')
        from laya_gateway.day6.common import write_new
        write_new(args.output, report(args.manifest, args.generation, args.decisions,
                                      run_id=args.run_id, rescores=args.rescore))


def write_figure(data, output):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    names = {'always-medium':'Always 7B', 'always-small':'Always 1.5B', 'laya-choice':'Laya choice',
             'nemotron-decision':'Nemotron 3.5 Decision', 'prompted-small':'Prompted 1.5B',
             'seeded-random-17':'Seeded random', 'success-cascade':'DistilBERT cascade'}
    rows = sorted(data['policies'], key=lambda r: (r['correct'], r['policy']))
    scores = [r['correct_completion_rate'] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4.8), layout='constrained')
    ax.barh([names.get(r['policy'], r['policy']) for r in rows], scores,
            color=['#1d61a9' if r['policy'] == 'nemotron-decision' else '#748296' for r in rows])
    ax.bar_label(ax.containers[0], [f'{score:.1%}' for score in scores], padding=5)
    ax.set_title('Local router validation', loc='left', fontweight='bold')
    ax.set_xlabel(f'Correct completions across {rows[0]["expected"]} matched validation prompts')
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_axisbelow(True)
    ax.grid(axis='x', alpha=.22)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as stream:
        fig.savefig(stream, format='png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    main()
