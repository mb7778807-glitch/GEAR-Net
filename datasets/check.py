"""Verify the five-crop phenotype, weather and split files without model fitting."""
import csv
import math
from collections import defaultdict
from datetime import date
from pathlib import Path

BASE = Path(__file__).resolve().parent
CROPS = {'maize': 8, 'faba': 4, 'apple': 3, 'wheat': 3, 'rice': 4}
FOLDS = ('1', '2', '3', '4', '5')


def check(ok, detail):
    if not ok:
        raise ValueError(f'Dataset check failed: {detail}')


def read(name):
    with (BASE / name).open(encoding='utf-8-sig', newline='') as stream:
        rows = csv.DictReader(stream)
        check(rows.fieldnames and len(set(rows.fieldnames)) == len(rows.fieldnames), name)
        for row in rows:
            check(None not in row and None not in row.values(), (name, rows.line_num))
            yield row


def indexed(rows, field):
    result = {}
    for row in rows:
        k = row[field]
        check(k and k not in result, (field, k))
        result[k] = row
    return result


def grouped(name):
    by_crop = defaultdict(list)
    for row in read(name):
        by_crop[row['crop']].append(row)
    check(by_crop.keys() == CROPS.keys(), name)
    return by_crop


def weather(crop, meta):
    dates = defaultdict(set)
    for row in read(f'{crop}/weather.csv'):
        env = row.pop('env')
        day = date.fromisoformat(row.pop('date'))
        check(env and day not in dates[env], (crop, env, day))
        check(row and all(math.isfinite(float(v)) for v in row.values()), (crop, env, day))
        dates[env].add(day)
    check(len(dates) == int(meta['environments']), (crop, 'environment count'))
    check(sum(map(len, dates.values())) == int(meta['daily_rows']), (crop, 'weather rows'))
    for env, days in dates.items():
        check(len(days) == (365 if crop == 'apple' else 150), (crop, env, 'weather window'))
    return dates.keys()


def observations(crop, meta, tasks):
    samples = list(read(f'{crop}/samples.csv'))
    ids = indexed(samples, 'ID')
    n = int(meta['materials'])
    check(len(ids) == len(samples) == n, (crop, 'sample count'))
    for i, sample in enumerate(samples):
        check(sample['index0'] == str(i) and sample['ID'].strip(), (crop, i))
    cols = indexed(tasks, 'column')
    observed = {column: set() for column in cols}
    seen = set()
    for row in read(f'{crop}/phenotypes.csv'):
        i = int(row.pop('index0'))
        check(0 <= i < n and i not in seen and samples[i]['ID'] == row.pop('ID'), (crop, i))
        seen.add(i)
        check(row.keys() == cols.keys(), (crop, 'phenotype columns'))
        for col, value in row.items():
            if value:
                check(math.isfinite(float(value)), (crop, i, col))
                observed[col].add(i)
    check(len(seen) == n, (crop, 'phenotype rows'))
    check(sum(map(len, observed.values())) == int(meta['observed_means']), (crop, 'means'))
    return observed


def verify_m1(crop, n, splits):
    assignments = indexed(splits, 'index0')
    check(assignments.keys() == {str(i) for i in range(n)}, (crop, 'M1 indices'))
    partitions = {f: defaultdict(set) for f in FOLDS}
    for i, row in assignments.items():
        roles = [row['fold_' + f] for f in FOLDS]
        check(roles.count('test') == 1, (crop, i, 'test count'))
        for fold, role in zip(FOLDS, roles):
            partitions[fold][role].add(int(i))
    for fold, roles in partitions.items():
        check(roles.keys() == {'fit', 'valid', 'test'}, (crop, fold, 'M1 roles'))
    return partitions


def verify_m2(crop, rows, tasks, masks):
    targets = {t['task_id'] for t in tasks.values() if t['m2_target'] == '1'}
    validations = defaultdict(set)
    for row in rows:
        tid, trait = row['task_id'], row['trait']
        target, valid = row['target'], row['validation_environment']
        context = (crop, tid, trait, target, valid)
        check(tid in targets and (tasks[tid]['trait'], tasks[tid]['env']) == (trait, target), context)
        excluded = row['excluded_environments'].split('|')
        check(target != valid and sorted(excluded) == sorted([target, valid]), context)
        check(valid in masks[trait] and valid not in validations[tid], context)
        validations[tid].add(valid)
        # Outer eligibility needs same-trait history outside the target. Inner
        # validation also withholds the validation environment from that history.
        source = set().union(*(ids for env, ids in masks[trait].items() if env not in excluded))
        outer = masks[trait][target] & (source | masks[trait][valid])
        inner = masks[trait][valid] & source
        check(len(outer) == int(row['outer_n']) > 0, (context, 'outer_n'))
        check(len(inner) == int(row['validation_n']) > 0, (context, 'validation_n'))
    check(validations.keys() == targets and all(len(v) == 3 for v in validations.values()),
          (crop, 'three inner validations per target'))
    return len(targets)


def main():
    cohorts = indexed(read('cohorts.csv'), 'crop')
    check(cohorts.keys() == CROPS.keys(), 'cohorts')
    traits, tasks, m1, m2 = map(grouped, ['traits.csv', 'tasks.csv', 'splits/m1.csv', 'splits/m2.csv'])
    total_tasks = total_folds = total_targets = total_n = 0
    for crop, meta in cohorts.items():
        dictionary = indexed(traits[crop], 'trait')
        check(len(indexed(traits[crop], 'code')) == len(dictionary) == CROPS[crop] == int(meta['traits']), crop)
        check(all(r['trait_name'] and r['source'] for r in dictionary.values()), (crop, 'dictionary'))
        table = indexed(tasks[crop], 'task_id')
        check(table.keys() == {str(i) for i in range(int(meta['phenotype_columns']))}, (crop, 'task IDs'))
        envs = weather(crop, meta)
        observed = observations(crop, meta, tasks[crop])
        n = int(meta['materials'])
        partitions = verify_m1(crop, n, m1[crop])
        masks = defaultdict(dict)
        for tid, task in table.items():
            trait, env, col = task['trait'], task['env'], task['column']
            check(env in envs and col == f'{trait}_{env}', (crop, tid, col))
            check(task['code'] == dictionary[trait]['code'], (crop, tid, 'code'))
            ids = observed[col]
            masks[trait][env] = ids
            check(len(ids) == int(task['observed']) > 0, (crop, col, 'observations'))
            check(task['m2_target'] in {'0', '1'}, (crop, col, 'M2 flag'))
            folds = task['m1_folds'].split('|') if task['m1_folds'] else []
            check(len(set(folds)) == len(folds) and set(folds) <= set(FOLDS), (crop, col, folds))
            for fold in folds:
                check(all(ids & group for group in partitions[fold].values()), (crop, col, fold))
            total_folds += len(folds)
        check(masks.keys() == dictionary.keys(), (crop, 'trait coverage'))
        total_targets += verify_m2(crop, m2[crop], table, masks)
        total_tasks += len(table)
        total_n += n
        print(f'{crop}: {n} samples, {len(dictionary)} traits, {len(table)} phenotype columns')
    check((total_n, total_tasks, total_folds, total_targets) == (6553, 218, 1027, 215), 'panel totals')
    print('Verified 22 traits, 1,027 M1 fold tasks and 215 M2 targets with 645 inner validations.')


if __name__ == '__main__':
    main()
