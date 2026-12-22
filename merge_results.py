"""
merge_results.py
================
Joins two batch_results.csv files into one, for example the AV 0/20/40 %
batch and the AV 60/80/100 % batch of the same VMS mode.

    python merge_results.py OLD.csv NEW.csv OUT.csv

Checks before writing:
  - both files contain one VMS Mode, and it is the same in both
  - no run_id appears twice
  - the two files share no AV share level

Nothing is changed in the input files. OUT.csv must not exist yet.
"""
import os
import sys
import csv


def read(path):
    with open(path, newline='') as f:
        r = csv.DictReader(f)
        return r.fieldnames, list(r)


def main():
    if len(sys.argv) != 4:
        sys.exit('usage: python merge_results.py OLD.csv NEW.csv OUT.csv')
    old_p, new_p, out_p = sys.argv[1:]
    if os.path.exists(out_p):
        sys.exit(f'{out_p} already exists - choose another name.')

    h_old, old = read(old_p)
    h_new, new = read(new_p)
    print(f'{old_p}: {len(old)} runs')
    print(f'{new_p}: {len(new)} runs')

    modes = {r.get('VMS Mode', '') for r in old} | {r.get('VMS Mode', '') for r in new}
    if len(modes) != 1:
        sys.exit(f'STOP - the files mix VMS modes: {sorted(modes)}')

    ids_old = {r['run_id'] for r in old}
    dup = ids_old & {r['run_id'] for r in new}
    if dup:
        sys.exit(f'STOP - {len(dup)} run_id values appear in both files, '
                 f'e.g. {sorted(dup)[0]}')

    av_old = {r.get('AV Share', '') for r in old}
    av_new = {r.get('AV Share', '') for r in new}
    if av_old & av_new:
        sys.exit(f'STOP - both files contain AV share {sorted(av_old & av_new)}')

    head = list(h_old) + [c for c in h_new if c not in h_old]
    with open(out_p, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=head, extrasaction='ignore')
        w.writeheader()
        w.writerows(old)
        w.writerows(new)

    print(f'\nVMS mode : {modes.pop()}')
    print(f'AV shares: {sorted(av_old | av_new, key=float)}')
    print(f'wrote {out_p}: {len(old) + len(new)} runs')


if __name__ == '__main__':
    main()
