"""
check_network.py
================
Confirms the network edits took, before you spend 14 hours on a batch.

    python check_network.py

Checks every edge on the path a vehicle takes from the count section to the end
of the bridge deck, and flags any speed step big enough to force artificial
braking. Run it after saving in netedit and send me the output.
"""
import os
import sys
import xml.etree.ElementTree as ET

_HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(_HERE)

NET = 'bridge_clean_net.xml'
DECK = '227607788.9'
STEP_WARN_KMH = 20.0


def main():
    if not os.path.exists(NET):
        sys.exit(f'{NET} not found — run this from your project folder.')
    root = ET.parse(NET).getroot()

    edges, order = {}, []
    for e in root.iter('edge'):
        if e.get('function') == 'internal':
            continue
        lanes = list(e.iter('lane'))
        if not lanes:
            continue
        edges[e.get('id')] = {
            'from': e.get('from'), 'to': e.get('to'),
            'n': len(lanes),
            'len': float(lanes[0].get('length', 0)),
            'kmh': [round(float(l.get('speed', 0)) * 3.6, 1) for l in lanes],
        }

    cur, seen = '52072135#0', set()
    while cur in edges and cur not in seen:
        seen.add(cur)
        order.append(cur)
        if cur == DECK:
            break
        nxt = [k for k, v in edges.items()
               if v['from'] == edges[cur]['to'] and k not in seen]
        if not nxt:
            break
        cur = sorted(nxt, key=lambda k: -edges[k]['len'])[0]

    print(f'\nPath from the count section to the end of the deck\n')
    print(f"  {'edge':<28}{'lanes':>6}{'length m':>10}{'speed km/h':>12}")
    print('  ' + '-' * 56)
    prev = None
    problems = []
    for eid in order:
        e = edges[eid]
        sp = e['kmh']
        txt = f"{sp[0]:.0f}" if len(set(sp)) == 1 else '/'.join(f'{v:.0f}' for v in sp)
        mark = ''
        if prev is not None and abs(sp[0] - prev) >= STEP_WARN_KMH:
            mark = f'   <-- {abs(sp[0] - prev):.0f} km/h step'
            problems.append((eid, prev, sp[0]))
        print(f"  {eid:<28}{e['n']:>6}{e['len']:>10.0f}{txt:>12}{mark}")
        prev = sp[0]

    print()
    for eid in ('E8', 'E9', 'E0'):
        if eid in edges:
            print(f"  {eid:<4} {edges[eid]['n']} lane(s)  "
                  f"{edges[eid]['kmh'][0]:.0f} km/h  "
                  f"{edges[eid]['len']:.0f} m")

    print()
    if problems:
        print('  NOT FIXED YET — speed steps found:')
        for eid, a, b in problems:
            print(f'    entering {eid}: {a:.0f} -> {b:.0f} km/h')
        print('\n  A step this size forces every vehicle to brake and then')
        print('  re-accelerate. Fix it in netedit before running the batch.')
    else:
        print('  OK — no speed step of 20 km/h or more anywhere on the path.')
        print('  The approach is consistent with the deck. Safe to continue.')
    print()


if __name__ == '__main__':
    main()
