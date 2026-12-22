"""
Highway_simulation.py
=====================
Eskisehir Highway (Dumlupınar Bulvarı, D200, Ankara) — westbound section.
"""
import os
import sys
import random
import time
import xml.etree.ElementTree as ET

_HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(_HERE)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

if 'SUMO_HOME' in os.environ:
    sys.path.append(os.path.join(os.environ['SUMO_HOME'], 'tools'))
else:
    sys.exit("Please declare environment variable 'SUMO_HOME'")

import traci
import traci.constants as tc
import traci_dynamic_interactions

try:
    import libsumo as _FAST
    try:
        import libsumo.constants as _FASTTC
    except ImportError:
        _FASTTC = tc
except Exception:
    _FAST = _FASTTC = None

BASE_CFG       = 'SUMO_Highway.sumocfg'
BASELINE_ROUTE = 'Sumo_Highway.rou.xml'

HEADLESS_BINARY = 'sumo-gui'
SIM_END        = '4200'
STEP_LENGTH    = '1'

WARMUP_END      = 600
ANALYSIS_START  = 600
ANALYSIS_END    = 4200

ALL_STRATEGIES = ['S0_NoVMS', 'S1_Speed', 'S2_Headway',
                  'S3_LaneCtrl', 'S4_LargeVeh', 'S5_Combined']
ALL_WEATHER    = ['dry', 'rainy_foggy']
ALL_COMPLIANCE = [0.25, 0.50, 0.75, 1.00]
ALL_SPEEDS     = [60, 70, 80, 90]
ALL_TAU        = [1.5, 2.0, 2.5]

TAU_CHANGE_RATE = 0.1

TAU_APPLY_MODE = 'openGap'

TAU_HOLD_S      = 300.0

TAU_REARM_MARGIN_S = 30.0

TAU_MAX_DECEL   = -1.0

VMS_STRATEGY = ALL_STRATEGIES

WEATHER      = ALL_WEATHER
COMPLIANCE   = ALL_COMPLIANCE
VMS_SPEED_KMH = ALL_SPEEDS
# The supervisor's decision: the advisory headway is NOT a factor in the full
# matrix. One value is used there; 1.5 / 2.0 / 2.5 are compared separately by
# tau_sensitivity.py and one of them is then chosen for the final batch.
VMS_TAU       = [2.0]

REP           = 0

GUI           = True

SHOW_WARNINGS = False

SECONDS_PER_RUN = 180

HIGHWAY_EDGES = {'1498514828', '136721970#0.93', '136721970#1'}

APPROACH_EDGES = {'136721970#0.93'}

VMS_EDGES = APPROACH_EDGES | {'136721970#1'}

ROAD_LIMIT_KMH = 110

RIGHT_LANE   = 0

LARGE_TYPES = {'Truck', 'Bus'}

LCV_TYPES   = set()

HEAVY_TYPES = LARGE_TYPES

BUS_TYPES   = {'Bus'}
TRUCK_TYPES = {'Truck'}

N_LANES = 3

LC_MODE_DEFAULT          = 1621
LC_MODE_NO_DISCRETIONARY = 1541
HV_LANE_SETTLE_S         = 30.0

VMS_MODE  = 'gradual'
VMS_DECEL = traci_dynamic_interactions.DECEL_MINOR

FLOW_DEPART_LANE = {}

WEATHER_VEHICLE_EFFECTS = {
    'dry':         {'tau_mult': 1.00, 'decel_mult': 1.00, 'speed_factor_mult': 1.00},
    'rainy_foggy': {'tau_mult': 1.30, 'decel_mult': 0.70, 'speed_factor_mult': 0.85},
}

VMS_STRATEGIES = {
    'S0_NoVMS':    {'uses_speed': False, 'heavy_only': False, 'uses_tau': False,
                    'lc': None, 'hv_lane': False,
                    'msg': '(no sign)'},
    'S1_Speed':    {'uses_speed': True,  'heavy_only': False, 'uses_tau': False,
                    'lc': None, 'hv_lane': False,
                    'msg': 'Reduce your speed to {v:.0f} km/h on the highway'},
    'S2_Headway':  {'uses_speed': False, 'heavy_only': False, 'uses_tau': True,
                    'lc': None, 'hv_lane': False,
                    'msg': 'Increase your following distance'},
    'S3_LaneCtrl': {'uses_speed': False, 'heavy_only': False, 'uses_tau': False,
                    'lc': LC_MODE_NO_DISCRETIONARY, 'hv_lane': False,
                    'msg': 'Avoid unnecessary lane changes on the highway'},

    'S4_LargeVeh': {'uses_speed': True,  'heavy_only': True,  'uses_tau': False,
                    'lc': None, 'hv_lane': True,
                    'msg': 'Large vehicles use the right lane, max {v:.0f} km/h'},
    'S5_Combined': {'uses_speed': True,  'heavy_only': False, 'uses_tau': True,
                    'lc': LC_MODE_NO_DISCRETIONARY, 'hv_lane': True,
                    'msg': 'Speed {v:.0f} / keep distance / avoid unnecessary '
                           'lane changes / large vehicles right'},
}


def sign_text(strategy, weather, demand_level, speed_kmh):
    """The message actually shown, given the strategy and the conditions.

    The displayed text must name EVERY action the model applies to a complying
    vehicle, and no action it does not apply. Compliance is a single decision to
    obey the sign, so a driver who obeys must be able to read, in the message,
    each of the things the model then makes them do. Earlier versions replaced
    the message under adverse weather or heavy demand — S5 could display
    "Heavy traffic, beware of sudden braking" while the model was applying a
    speed cap, a headway advisory, a lane-change restriction and a lane
    assignment. The condition is now a PREFIX on the strategy's own message,
    so it adds context without ever removing an instruction.
    """
    s = VMS_STRATEGIES[strategy]
    if strategy == 'S0_NoVMS':
        return s['msg']

    if strategy == 'S1_Speed' and speed_kmh >= ROAD_LIMIT_KMH:
        # At the advisory equal to the road limit there is no numeric
        # reduction to display, so the sign states that harmonisation is on.
        body = 'Speed harmonization is active on this highway section'
    else:
        body = s['msg'].format(v=speed_kmh)

    if weather == 'rainy_foggy':
        return f'Rain and fog - {body[0].lower()}{body[1:]}'
    if demand_level >= 1.2:
        return f'Heavy traffic - {body[0].lower()}{body[1:]}'
    return body

SCALE_TO_ABSOLUTE = False

SCALE_WARMUP = True

LARGE_MULTIPLIERS = [1, 2, 3]

AV_TYPE     = 'AV'
AV_SOURCE_TYPES = {'Car'}
AV_SHARES   = [0.6, 0.8, 1.0]

BASE_SCENARIOS = [
    {'id': 'S1_D80_L1x',   'demand': 0.8, 'large_mult': 1},
    {'id': 'S2_D80_L2x',   'demand': 0.8, 'large_mult': 2},
    {'id': 'S3_D80_L3x',   'demand': 0.8, 'large_mult': 3},
    {'id': 'S4_D100_L1x',  'demand': 1.0, 'large_mult': 1},
    {'id': 'S5_D100_L2x',  'demand': 1.0, 'large_mult': 2},
    {'id': 'S6_D100_L3x',  'demand': 1.0, 'large_mult': 3},
    {'id': 'S7_D120_L1x',  'demand': 1.2, 'large_mult': 1},
    {'id': 'S8_D120_L2x',  'demand': 1.2, 'large_mult': 2},
    {'id': 'S9_D120_L3x',  'demand': 1.2, 'large_mult': 3},
]
HEAVY_LABELS = {1: 'L1x', 2: 'L2x', 3: 'L3x'}

SCENARIOS = [{**b, 'id': f"{b['id']}_AV{int(round(av * 100))}", 'av_share': av}
             for av in AV_SHARES for b in BASE_SCENARIOS]


def is_warmup(flow):
    """Warmup and main flows differ by begin time, not by id prefix."""
    return float(flow.get('begin', 0)) < WARMUP_END


def get_baseline_totals(root):
    """Sum perHour for the main (non-warmup) flows, split by vehicle category."""
    large_total, other_total = 0.0, 0.0
    for flow in root.iter('flow'):
        if is_warmup(flow):
            continue
        per_hour = float(flow.get('perHour', 0))
        if flow.get('type', '') in LARGE_TYPES:
            large_total += per_hour
        else:
            other_total += per_hour
    return large_total, other_total


def baseline_veh_h():
    """The measured total the route file describes, in vehicles per hour."""
    l, o = get_baseline_totals(ET.parse(BASELINE_ROUTE).getroot())
    return l + o


def observed_large_share():
    """The large-vehicle share actually counted on site.

    Large means the types that behave as large vehicles in the model — the
    trucks and the buses. Car is counted as light.
    """
    l, o = get_baseline_totals(ET.parse(BASELINE_ROUTE).getroot())
    return l / (l + o) if (l + o) > 0 else 0.0


def make_route_file(scenario):
    """Write the route file for one volume / large-vehicle scenario.

    The route file IS the measurement: its flows are the counts taken on the
    highway over 1 h, already converted to vehicles per hour. 100% demand is
    therefore the file's own total, and the 80% and 120% levels are that total
    multiplied by 0.8 and 1.2. Nothing from any other source enters here.

    The large-vehicle levels are multiples of the share that was observed, not
    round numbers chosen in advance. With an observed share of s, the three
    levels are s, 2s and 3s. The total is held constant, so raising the large
    share lowers the light share by the same amount. No vehicle type that was
    not observed is introduced, and the composition WITHIN the large group —
    Truck and Bus in their observed proportions — is preserved,
    because every large flow is scaled by the same factor.
    """
    tree = ET.parse(BASELINE_ROUTE)
    root = tree.getroot()
    baseline_large, baseline_other = get_baseline_totals(root)
    baseline_total = baseline_large + baseline_other
    obs_share = baseline_large / baseline_total if baseline_total > 0 else 0.0

    demand = scenario['demand']
    mult   = scenario['large_mult']

    target_total = baseline_total * demand
    target_share = obs_share * mult
    if target_share > 1.0:
        raise ValueError(f"large share {target_share:.1%} exceeds 100% — "
                         f"multiplier {mult} is too high for an observed "
                         f"share of {obs_share:.2%}")
    target_large = target_total * target_share
    target_other = target_total - target_large
    large_scale  = (target_large / baseline_large) if baseline_large > 0 else 0.0
    other_scale  = (target_other / baseline_other) if baseline_other > 0 else 0.0

    av = float(scenario.get('av_share', 0.0))
    written_l = written_o = written_av = 0.0
    av_flows = []
    for flow in list(root.iter('flow')):
        fid = flow.get('id', '')
        large = flow.get('type', '') in LARGE_TYPES

        if (not is_warmup(flow)) or SCALE_WARMUP:
            ph = (float(flow.get('perHour', 0))
                  * (large_scale if large else other_scale))
            flow.set('perHour', f'{ph:.2f}')
            if not is_warmup(flow):
                if large:
                    written_l += ph
                else:
                    written_o += ph

        if fid in FLOW_DEPART_LANE:
            flow.set('departLane', FLOW_DEPART_LANE[fid])

        if av >= 1.0 and flow.get('type', '') in AV_SOURCE_TYPES:
            flow.set('type', AV_TYPE)
            flow.attrib.pop('color', None)
            if not is_warmup(flow):
                written_av += float(flow.get('perHour', 0))
        elif av > 0 and flow.get('type', '') in AV_SOURCE_TYPES:
            ph = float(flow.get('perHour', 0))
            twin = ET.Element('flow', dict(flow.attrib))
            twin.set('id', f'{fid}_AV')
            twin.set('type', AV_TYPE)
            twin.set('perHour', f'{ph * av:.2f}')
            twin.attrib.pop('color', None)
            flow.set('perHour', f'{ph * (1.0 - av):.2f}')
            av_flows.append((flow, twin))
            if not is_warmup(flow):
                written_av += ph * av

    for flow, twin in av_flows:
        root.insert(list(root).index(flow) + 1, twin)

    tot = written_l + written_o
    print(f"    {tot:.0f} veh/h, large {written_l / tot:.2%} "
          f"({mult}x observed {obs_share:.2%})"
          f", AV {written_av / tot:.2%} of all ({av:.0%} of cars)"
          f"{'' if SCALE_WARMUP else '   (warmup left at baseline)'}")

    out = f"rou_{scenario['id']}.xml"
    tree.write(out, encoding='unicode', xml_declaration=True)
    return out


def apply_weather_effects(conn, weather):
    """
    Adjust every vehicle type's behaviour for adverse weather. Applied once at
    the start of the run, to all types, so it reaches 100% of vehicles —
    weather is not something a driver can choose not to comply with.
    """
    if weather == 'dry':
        return
    e = WEATHER_VEHICLE_EFFECTS[weather]
    for vt in conn.vehicletype.getIDList():
        try:
            conn.vehicletype.setTau(vt, conn.vehicletype.getTau(vt) * e['tau_mult'])
            decel = conn.vehicletype.getDecel(vt) * e['decel_mult']
            conn.vehicletype.setDecel(vt, decel)

            conn.vehicletype.setEmergencyDecel(vt, max(decel, decel * 1.5))
            conn.vehicletype.setSpeedFactor(
                vt, conn.vehicletype.getSpeedFactor(vt) * e['speed_factor_mult'])
        except Exception:
            pass


class VMS:
    """
    Applies the VMS strategy to complying vehicles while they are on the
    highway section, and puts their original settings back when they leave, so the
    effect is bounded to the signed section instead of following the vehicle
    across the whole network.
    """

    def __init__(self, strategy_id, compliance, conn, rng,
                 speed_kmh=None, tau_s=None, step_length=1.0):
        self.s = VMS_STRATEGIES[strategy_id]
        self.strategy_id = strategy_id
        self.compliance = compliance
        self.conn = conn
        self.rng = rng
        self.dt = float(step_length)

        self.speed = ((speed_kmh / 3.6)
                      if (self.s['uses_speed'] and speed_kmh) else None)
        self.tau_target = tau_s if (self.s['uses_tau'] and tau_s) else None
        self.settle_steps = max(1, int(round(HV_LANE_SETTLE_S / self.dt)))

        self.decision = {}
        self.saved = {}
        self.inside = set()
        self.treated = 0
        self.n = 0

        self.res_max = 0.0
        self.res_sum = 0.0
        self.res_n = 0
        self.gap_rearms = 0

    def complies(self, vid):
        if vid not in self.decision:
            self.decision[vid] = (self.rng.random() < self.compliance)
        return self.decision[vid]

    def step(self):
        self.n += 1
        if self.strategy_id == 'S0_NoVMS':
            return

        now = set()
        for e in sorted(VMS_EDGES):
            try:
                now.update(self.conn.edge.getLastStepVehicleIDs(e))
            except Exception:
                pass

        for vid in sorted(self.inside - now):
            try:
                if self.conn.vehicle.getRoadID(vid).startswith(':'):
                    now.add(vid)
            except Exception:
                pass

        for vid in sorted(now - self.inside):
            self.enter(vid)
        for vid in sorted(self.inside - now):
            self.leave(vid)
        self.inside = now

        for vid in sorted(now):
            v = self.saved.get(vid)
            if not v or not v['on']:
                continue
            self.ramp_speed(vid, v)
            self.open_gap(vid, v)
            self.hold_right(vid, v)

    def ramp_speed(self, vid, v):
        """Lower the speed cap towards the advisory at VMS_DECEL per second.

        The advisory is reached gradually instead of in one step, so a
        complying vehicle slows at no more than VMS_DECEL (Wang et al. 2025,
        the lower bound of the minor deceleration band).
        """
        r = v.get('ramp')
        if not r:
            return
        r['k'] += 1
        cap = max(r['target'], r['start'] - VMS_DECEL * self.dt * r['k'])
        try:
            self.conn.vehicle.setMaxSpeed(vid, cap)
        except Exception:
            return
        if cap <= r['target']:
            v['ramp'] = None

    def hold_right(self, vid, v):
        """Keep heavy vehicles in the right lane, and only restrict lane
        changing once the vehicle has actually reached it."""
        if not (self.s['hv_lane'] and v['heavy']):
            return
        try:
            in_right = (self.conn.vehicle.getLaneIndex(vid) == RIGHT_LANE)
        except Exception:
            return
        if in_right:
            if self.s['lc'] is not None and not v['lc_set']:
                try:
                    self.conn.vehicle.setLaneChangeMode(vid, self.s['lc'])
                    v['lc_set'] = True
                except Exception:
                    pass
            return
        if self.n - v['t_in'] > self.settle_steps and not v['lc_set']:
            if self.s['lc'] is not None:
                try:
                    self.conn.vehicle.setLaneChangeMode(vid, self.s['lc'])
                    v['lc_set'] = True
                except Exception:
                    pass
            return
        if self.n % 10 == 0:
            try:
                self.conn.vehicle.changeLane(vid, RIGHT_LANE, 20.0)
            except Exception:
                pass

    def enter(self, vid):
        c = self.conn
        try:
            lc0 = c.vehicle.getLaneChangeMode(vid)
        except Exception:
            lc0 = LC_MODE_DEFAULT
        try:
            # The BASE type, resolved once and stored. SUMO renames a vehicle's
            # type to "typeid@vehid" the moment any vType attribute is set on it
            # individually, so getTypeID must never be trusted after the first
            # intervention. Everything downstream reads v['vtype'], not the
            # live type id.
            base = c.vehicle.getTypeID(vid).split('@', 1)[0]
            v = {'max':      c.vehicle.getMaxSpeed(vid),
                 'tau':      c.vehicle.getTau(vid),
                 'lc':       lc0,
                 'vtype':    base,
                 'heavy':    base in LARGE_TYPES,
                 'on':       False,
                 'lc_set':   False,
                 'gap_set':  False,
                 't_gap':    self.n,
                 't_in':     self.n}
        except Exception:
            return
        self.saved[vid] = v

        if not self.complies(vid):
            return
        v['on'] = True
        self.treated += 1
        s = self.s

        try:
            if self.speed is not None and (not s['heavy_only'] or v['heavy']):
                target = min(self.speed, v['max'])
                if VMS_MODE == 'instant':
                    c.vehicle.setMaxSpeed(vid, target)
                else:
                    start = max(c.vehicle.getSpeed(vid), target)
                    v['ramp'] = {'start': start, 'target': target, 'k': 0}
            if s['lc'] is not None and not (s['hv_lane'] and v['heavy']):
                c.vehicle.setLaneChangeMode(vid, s['lc'])
                v['lc_set'] = True
            if s['hv_lane'] and v['heavy']:
                c.vehicle.changeLane(vid, RIGHT_LANE, 20.0)
        except Exception:
            pass

        self.open_gap(vid, v)

    def open_gap(self, vid, v):
        """Apply the advisory headway with SUMO's own gap-opening controller.

        openGap raises the desired time headway (tau) gradually at a controlled
        rate and holds it, and it accepts a deceleration cap so the transition
        does not force harsh braking. That is what a headway advisory asks a
        driver to do; writing tau directly instead produces a step change the
        car-following model must brake to satisfy.

        Signature (TraCI):
            openGap(vehID, newTimeHeadway, newSpaceHeadway, duration,
                    changeRate, maxDecel=-1, referenceVehID=None)

        newSpaceHeadway is passed as -1, which leaves minGap untouched: the
        advisory is about time headway only.
        """
        if self.tau_target is None:
            return
        if self.tau_target <= v['tau']:
            return
        if v['gap_set']:
            # openGap holds the requested headway for TAU_HOLD_S and then
            # releases it. A vehicle that is still inside the signed section
            # when that expires would silently stop being controlled, so the
            # request is renewed shortly before it lapses. The control then
            # lasts exactly as long as the vehicle is in the section, whatever
            # the residence time turns out to be, and it is still cancelled
            # explicitly in leave().
            if (v['gap_set'] == 'tau'
                    or (self.n - v['t_gap']) * self.dt
                    < TAU_HOLD_S - TAU_REARM_MARGIN_S):
                return
            self.gap_rearms += 1
        if TAU_APPLY_MODE == 'setTau':
            try:
                self.conn.vehicle.setTau(vid, self.tau_target)
                v['gap_set'] = 'tau'
            except Exception:
                pass
            return
        try:
            self.conn.vehicle.openGap(vid, self.tau_target, -1.0,
                                      TAU_HOLD_S, TAU_CHANGE_RATE,
                                      TAU_MAX_DECEL)
            v['gap_set'] = True
            v['t_gap'] = self.n
        except Exception:
            pass

    def leave(self, vid):
        v = self.saved.pop(vid, None)
        if not v:
            return
        res = (self.n - v['t_in']) * self.dt
        self.res_max = max(self.res_max, res)
        self.res_sum += res
        self.res_n += 1
        if not v['on']:
            return
        try:
            self.conn.vehicle.setMaxSpeed(vid, v['max'])
            self.conn.vehicle.setLaneChangeMode(vid, v['lc'])
        except Exception:
            pass
        if v.get('gap_set'):
            if v['gap_set'] != 'tau':
                # Deactivate gap control: the documented form is
                # newTimeHeadway = duration = maxDecel = -1.
                try:
                    self.conn.vehicle.openGap(vid, -1.0, -1.0, -1.0, -1.0, -1.0)
                except Exception:
                    pass
            try:
                self.conn.vehicle.setTau(vid, v['tau'])
            except Exception:
                pass


def run_info(strategy, weather, speed_kmh, compliance, tau_s=None):
    """The Run info sheet for ONE cell of the sweep."""
    import datetime
    t = traci_dynamic_interactions
    uses = VMS_STRATEGIES[strategy]['uses_speed']
    uses_tau = VMS_STRATEGIES[strategy]['uses_tau']
    return [
        ('Generated',         datetime.datetime.now().strftime('%Y-%m-%d %H:%M')),
        ('VMS strategy',      strategy),
        ('Sign message',      sign_text(strategy, weather, 1.0, speed_kmh)),
        ('Weather',           weather),
        ('VMS advisory speed', f'{speed_kmh} km/h'
                              f"{'' if uses else ' (not used by this strategy)'}"),
        ('VMS advisory headway', f'{tau_s} s'
                              f"{'' if uses_tau else ' (not used by this strategy)'}"),
        ('Headway applied by', f'openGap(rate {TAU_CHANGE_RATE} s/s, '
                              f'hold {TAU_HOLD_S:.0f} s, '
                              f'maxDecel {TAU_MAX_DECEL})'),
        ('VMS mode',          VMS_MODE),
        ('Advisory speed reached at', 'instantly (one step)'
                              if VMS_MODE == 'instant' else
                              f'{VMS_DECEL} m/s2 '
                              f'(DECEL_MINOR, Wang et al. 2025)'),
        ('Lane-change mode',  f'{VMS_STRATEGIES[strategy]["lc"]} '
                              f'(default {LC_MODE_DEFAULT})'),
        ('Road limit on section', f'{ROAD_LIMIT_KMH} km/h (network value, not a factor)'),
        ('Compliance',        f'{compliance:.0%}'),
        ('Repetition (seed)', REP),
        ('Warmup',            f'0-{WARMUP_END} s (excluded)'),
        ('Analysis window',   f'{ANALYSIS_START}-{ANALYSIS_END} s'),
        ('Simulation end',    f'{SIM_END} s'),
        ('Step length',       f'{STEP_LENGTH} s'),
        ('Analysis edges',    ', '.join(sorted(HIGHWAY_EDGES))),
        ('Sign placed on',    ', '.join(sorted(APPROACH_EDGES))),
        ('Section length',    '1766 m westbound mainline (1498514828 718 m + 136721970#0.93 447 m + 136721970#1 601 m)'),
        ('Number of lanes',   f'{N_LANES}'),
        ('Section grade',     'as built in Eskisehir_Highway.net.xml'),
        ('Lane width',        'network default (3.2 m unless set in netedit)'),
        ('Volume levels',     ', '.join(
            f'{d:.0%}={baseline_veh_h() * d:.0f} veh/h'
            for d in sorted({s['demand'] for s in SCENARIOS}))),
        ('Volume source',     f'{BASELINE_ROUTE} — counted over 1 h, '
                              f'converted to veh/h'),
        ('Large vehicle types', ', '.join(sorted(LARGE_TYPES))),
        ('LCV types',         (', '.join(sorted(LCV_TYPES)) or '-')
                              + ' (none in this project)'),
        ('Observed large share', f'{observed_large_share():.2%}'),
        ('Large levels',      ', '.join(f'{m}x = {observed_large_share()*m:.2%}'
                                        for m in LARGE_MULTIPLIERS)),
        ('Weather tau x',     WEATHER_VEHICLE_EFFECTS[weather]['tau_mult']),
        ('Weather decel x',   WEATHER_VEHICLE_EFFECTS[weather]['decel_mult']),
        ('Weather speed x',   WEATHER_VEHICLE_EFFECTS[weather]['speed_factor_mult']),
        ('TTC threshold',     f'{t.TTC_THRESHOLD} s'),
        ('DRAC threshold',    f'{t.DRAC_THRESHOLD} m/s2'),
        ('Headway threshold', f'{t.HEADWAY_THRESHOLD} s'),
        ('PICUD threshold',   f'{t.PICUD_THRESHOLD} m'),
        ('Hard braking threshold', f'{t.HARD_BRAKE_THRESHOLD} m/s2'),
        ('Jerk thresholds',   f'+{t.JERK_THRESHOLD_POS} / '
                              f'{t.JERK_THRESHOLD_NEG} m/s3'),
        ('AV shares',         ', '.join(f'{a:.0%}' for a in AV_SHARES)
                              + f' of {", ".join(sorted(AV_SOURCE_TYPES))} flows'),
        ('AV vehicle type',   f'{AV_TYPE}: ACC, decel 3.0, tau 1.5, sigma 0.1, '
                              f'speedFactor 1, speedDev 0 (Nippold et al. 2022, '
                              f'Table 1; as defined in {BASELINE_ROUTE})'),
        ('Route file',        BASELINE_ROUTE),
    ]


def run_scenario(sc, strategy, weather, speed_kmh, compliance,
                 rep=0, route_file=None, port=None, gui=False,
                 show_warnings=False, tau_s=None):
    """
    Run ONE cell: one scenario, one strategy, one weather, one speed limit,
    one compliance level, one repetition. Returns (metrics, metrics_w).

    Used both by main() below (sequential, one setting at a time) and by
    run_batch.py (parallel, sweeping all of them).
    """
    use_fast = (not gui) and _FAST is not None
    conn, consts = (_FAST, _FASTTC) if use_fast else (traci, tc)
    traci_dynamic_interactions.bind(conn, consts)
    traci_dynamic_interactions.configure(
        ANALYSIS_EDGES=HIGHWAY_EDGES,
        HEAVY_VTYPES=LARGE_TYPES,
        LCV_VTYPES=LCV_TYPES,
        AV_VTYPES={AV_TYPE},
        BUS_VTYPES=BUS_TYPES,
        TRUCK_VTYPES=TRUCK_TYPES,
        N_LANES=N_LANES,

        POSTED_SPEED_MS=ROAD_LIMIT_KMH / 3.6)

    if route_file is None:
        route_file = make_route_file(sc)

    if use_fast:
        binary = 'sumo'
    else:
        binary = 'sumo-gui' if gui else HEADLESS_BINARY
    cmd = [
        binary, '-c', BASE_CFG,
        '--route-files',        route_file,
        '--step-length',        STEP_LENGTH,
        '--lateral-resolution', '0.1',
        '--end',                SIM_END,

        '--seed',               str(rep),
        '--no-step-log',        'true',
    ]
    if not show_warnings:
        cmd += ['--no-warnings', 'true']
    if binary == 'sumo-gui':
        cmd += ['--start', 'true', '--delay', '0', '--quit-on-end', 'true']

    if port is not None and conn is traci:
        conn.start(cmd, port=port)
    else:
        conn.start(cmd)

    try:
        apply_weather_effects(conn, weather)

        rng = random.Random(rep)
        vms = VMS(strategy, compliance, conn, rng, speed_kmh=speed_kmh,
                  tau_s=tau_s, step_length=float(STEP_LENGTH))

        ttag = (f"_T{tau_s}" if VMS_STRATEGIES[strategy]['uses_tau'] else '')
        sc_ext = {**sc, 'id': f"{sc['id']}_{strategy}_{weather}"
                              f"_V{speed_kmh}{ttag}"
                              f"_C{int(compliance*100)}_R{rep}"}

        metrics, metrics_w = traci_dynamic_interactions.run_ssm_engine(
            sc_ext, HEAVY_LABELS,
            analysis_start=ANALYSIS_START,
            analysis_end=ANALYSIS_END,
            controller=vms,
            step_length=float(STEP_LENGTH),
        )
    finally:
        try:
            conn.close()
        except Exception:
            pass

    for d in (metrics, metrics_w):
        d['Scenario']      = sc['id']
        d['VMS Strategy']  = strategy
        d['Weather']       = weather
        d['VMS Speed']     = (speed_kmh
                              if VMS_STRATEGIES[strategy]['uses_speed'] else '')
        d['VMS Tau']       = (tau_s
                              if VMS_STRATEGIES[strategy]['uses_tau'] else '')
        d['Compliance']    = compliance
        d['Compliance Applies'] = (0 if strategy == 'S0_NoVMS' else 1)
        d['Rep']           = rep
        d['AV Share']      = sc.get('av_share', 0.0)
        d['VMS Mode']      = VMS_MODE
        d['Sign Message']  = sign_text(strategy, weather,
                                       sc['demand'], speed_kmh)
    return metrics, metrics_w


def as_list(x):
    """A setting may be one value or a list of values. Always give back a list."""
    return list(x) if isinstance(x, (list, tuple, set)) else [x]


def build_cells():
    """Every combination worth running, with the meaningless ones dropped.

    Dropped because they would be duplicate simulations, not because they are
    uninteresting:
      - S0 shows no sign, so no driver can comply with it: every compliance
        level would produce the identical run.
      - S2 and S3 display no speed, so all four advisory speeds would produce
        the identical run.
    """
    cells = []
    for strategy in as_list(VMS_STRATEGY):
        spec = VMS_STRATEGIES[strategy]
        speeds = (as_list(VMS_SPEED_KMH) if spec['uses_speed']
                  else [as_list(VMS_SPEED_KMH)[0]])
        taus = (as_list(VMS_TAU) if spec['uses_tau']
                else [as_list(VMS_TAU)[0]])
        comps = ([1.00] if strategy == 'S0_NoVMS' else as_list(COMPLIANCE))
        for weather in as_list(WEATHER):
            for speed in speeds:
                for tau in taus:
                    for comp in comps:
                        cells.append((strategy, weather, speed, tau, comp))
    return cells


def main():
    """Run every combination of the settings at the top of this file, over all
    9 scenarios."""
    cells = build_cells()
    n_runs = len(cells) * len(SCENARIOS)
    hours = n_runs * SECONDS_PER_RUN / 3600

    print(f'\n{len(cells)} combinations x {len(SCENARIOS)} scenarios '
          f'= {n_runs} runs')
    print(f'  strategies : {as_list(VMS_STRATEGY)}')
    print(f'  weather    : {as_list(WEATHER)}')
    print(f'  compliance : {as_list(COMPLIANCE)}')
    print(f'  VMS speeds : {as_list(VMS_SPEED_KMH)}  '
          f'(used by S1, S4, S5 only)')
    print(f'  VMS tau    : {as_list(VMS_TAU)}  (used by S2, S5 only)')
    print(f'  repetition : {REP}    GUI: {GUI}')
    print(f'  estimated  : {hours:.1f} h at {SECONDS_PER_RUN}s per run, '
          f'one at a time')
    if n_runs > 60 and GUI:
        print('\n  GUI is ON for a long sweep — a SUMO window will open and '
              'close\n  for every one of those runs. Set GUI = False unless '
              'you mean it.')
    if hours > 12:
        print('\n  This is a long sequential run. run_batch.py does the same '
              'work\n  across several cores at once and can resume after a '
              'stop.')
    print()

    print('Building route files ...')
    route_files = {sc['id']: make_route_file(sc) for sc in SCENARIOS}
    print()

    t_start, done, failed = time.time(), 0, []
    per_cell = {}
    combined = []

    for strategy, weather, speed, tau, comp in cells:
        shown = sign_text(strategy, weather, 1.0, speed)
        vtxt = (f'V{speed}' if VMS_STRATEGIES[strategy]['uses_speed'] else 'V--')
        ttxt = (f'T{tau}' if VMS_STRATEGIES[strategy]['uses_tau'] else 'T--')
        print(f'--- {strategy} | {weather} | {vtxt} | {ttxt} | C{int(comp*100)} '
              f': "{shown}" ---')

        win, full, prof = [], [], []
        for sc in SCENARIOS:
            t0 = time.time()
            try:
                metrics, metrics_w = run_scenario(
                    sc, strategy, weather, speed, comp,
                    rep=REP, route_file=route_files[sc['id']],
                    gui=GUI, show_warnings=SHOW_WARNINGS, tau_s=tau)
            except Exception as e:
                failed.append((strategy, weather, speed, comp, sc['id'],
                               f'{type(e).__name__}: {e}'))
                print(f"    {sc['id']:<14} FAILED  {type(e).__name__}: {e}")
                continue

            prof += metrics_w.pop('_section_profile', [])
            win.append(metrics_w)
            full.append(metrics)
            combined.append(metrics_w)
            done += 1

            rate = (time.time() - t_start) / done
            eta = (n_runs - done) * rate / 60
            print(f"    {sc['id']:<14} {time.time() - t0:5.0f}s   "
                  f"speed {metrics_w.get('Avg Speed (m/s)', '?')} m/s   "
                  f"| {done}/{n_runs}  ETA {eta:.0f} min")

        per_cell[(strategy, weather, speed, tau, comp)] = (win, full, prof)
        print()

    write_per_cell = len(cells) <= 12

    for (strategy, weather, speed, tau, comp), (win, full, prof) in \
            per_cell.items():
        if not win:
            continue
        if write_per_cell:
            tag = (f'{strategy}_{weather}_V{speed}_T{tau}'
                   f'_C{int(comp * 100)}')
            traci_dynamic_interactions.write_excel(
                {'Window': win, 'Incl warmup': full, 'Conflict profile': prof},
                f'results_{tag}.xlsx',
                info=run_info(strategy, weather, speed, comp, tau))

    if len(cells) > 1 and combined:
        traci_dynamic_interactions.write_excel(
            {'Window': combined}, 'results_sweep.xlsx')
        print('Wrote results_sweep.xlsx  (every run in one sheet)')
    if write_per_cell:
        print(f'Wrote {len([1 for v in per_cell.values() if v[0]])} '
              f'results_*.xlsx files')
    else:
        print(f'{len(cells)} combinations is too many for one file each — '
              'only the\n  combined workbook was written. Use run_batch.py '
              'for sweeps this size:\n  it runs in parallel and writes a '
              'resumable CSV.')

    mins = (time.time() - t_start) / 60
    print(f'\nFinished {done}/{n_runs} runs in {mins:.0f} min.')
    if failed:
        print(f'\n{len(failed)} failed:')
        for st, w, sp, c, scid, err in failed[:20]:
            print(f'  {st} {w} V{sp} C{int(c*100)} {scid}  {err}')
        if len(failed) > 20:
            print(f'  ... and {len(failed) - 20} more')
    print()

if __name__ == '__main__':
    main()
