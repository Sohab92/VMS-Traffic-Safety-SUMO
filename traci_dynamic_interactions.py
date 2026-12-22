"""
traci_dynamic_interactions.py
=============================
SSM and traffic-state calculation engine for the bridge simulation.

Called by Bridge_simulation.py:

    metrics, metrics_w = run_ssm_engine(sc, HEAVY_LABELS,
                                        analysis_start=..., analysis_end=...,
                                        controller=vms, step_length=1.0)

Every row carries the scenario inputs AND the measured traffic state AND the
SSM outputs, so the summary file feeds straight into the Stage 3 prediction
model with no re-running.

WHAT IS MEASURED, against the Stage 1 variable list
---------------------------------------------------
  traffic volume ................. Demand Level, Total Vehicles, Throughput
  heavy vehicle ratio ............ Heavy Share (obs), Bus Share, Truck Share
  average speed .................. Avg Speed
  speed variability .............. Speed Std
  lane-based speed difference .... Lane Speed Range, Lane Speed Std
  density ........................ Density (veh/km/lane)
  occupancy ...................... Occupancy (%)
  queue formation ................ Halting Vehicles (mean/max)
  following distance ............. Avg Gap, Avg Time Headway, Avg DHW
  lane-changing rate ............. Lane Changes per 100vkm
  driver compliance rate ......... Compliance (set by Bridge_simulation)
  weather condition .............. Weather (set by Bridge_simulation)

  plus, from the Model A / Stage 4 variable lists:
  accel-decel variability ........ Accel Std
  hard braking events ............ Hard Braking per 100vkm
  lane distribution of heavies ... Heavy Lane 0/1/2 Share
  speed limit compliance ......... Over Limit Share
  delay / travel time ............ Mean Time Loss
  throughput ..................... Throughput (veh)

NOT measured, and why
---------------------
  visibility, road surface ....... these ARE the weather condition — fog is
                                   the visibility term, decel_mult 0.70 is the
                                   road surface term. Separating them would
                                   mean adding weather levels, not columns.
  bridge grade, length, lanes,
  lane width ..................... fixed by the network, identical in every
                                   run, so they cannot be model inputs. They
                                   are recorded on the Run info sheet instead.
  maintenance / lane closure ..... needs a second network.
  AV/AHV penetration ............. needs AV vehicle types and another factor
                                   level; the plan itself calls it optional.
ALL 14 Stage 2 SSM metrics are computed:
  TTC, MTTC, TET, TIT, THW, DHW, DRAC, PICUD, PSD, CPI, DeltaS, DeltaV,
  MaxD, Jerk.

  The plan says to SELECT 3-5 of them for the analysis. They are all measured
  so the choice can be made from the data rather than in advance — but the
  thesis should report a chosen subset, not all fourteen. TTC, DRAC, THW and
  PICUD are the four already used as conflict criteria; TET and TIT express
  the same TTC information as exposure rather than as counts.

  DeltaV is a SEVERITY measure and needs vehicle masses, which SUMO does not
  carry. See VEHICLE_MASS below — fill it in before quoting DeltaV.
"""
import csv
import math

import traci
import traci.constants as tc

# ── SSM thresholds ────────────────────────────────────────────────────────────
# Every value below is either from the supervisor's roadmap or from a named
# source. Nothing here is a guess. See Factor_Table.md for the full argument.

TTC_THRESHOLD     = 2.0    # s   — roadmap: "if TTC < 2 s, this can be
                           #       considered risky"
TTC_THRESHOLD_ALT = 4.0    # s   — reported alongside, so the result can be
                           #       shown not to depend on one threshold choice
DRAC_THRESHOLD    = 3.35   # m/s^2 — Archer (2005), KTH: risk when DRAC exceeds
                           #       3.35 m/s^2. The roadmap offered 3.0 or 3.35;
                           #       3.35 is the value with a traceable origin.
DRAC_THRESHOLD_ALT = 3.0   # m/s^2 — the roadmap's other candidate, reported as
                           #       a sensitivity check
HEADWAY_THRESHOLD = 1.5    # s   — roadmap: "if time headway < 1.5 s"
PICUD_THRESHOLD   = 0.0    # m   — definitional: below 0 the vehicles collide
REACTION_TIME     = 1.0    # s

MTTC_THRESHOLD    = 2.0    # s, matched to TTC so the two are comparable
PSD_THRESHOLD     = 1.0    # definitional: below 1 the remaining distance is
                           # shorter than the distance needed to stop

# Jerk — Feng & Manser (2017), Accident Analysis and Prevention. 99.9th
# percentile of naturalistic driving jerk. Their thresholds depend on the
# differentiation window; our step length is 1.0 s, which is their 1.0 s row:
#   0.2 s window  +4.41 / -4.91      1.0 s window  +1.07 / -1.47
#   0.6 s window  +1.99 / -2.18      1.8 s window  +0.78 / -1.15
# Asymmetric, because acceleration jerk and braking jerk are not symmetric.
JERK_THRESHOLD_POS = 1.07    # m/s^3
JERK_THRESHOLD_NEG = -1.47   # m/s^3
JERK_THRESHOLD     = 1.07    # kept for any code reading the old single value

# Observed deceleration severity bands — Wang et al. (2025), Traffic Injury
# Prevention 26(1):102-110. K-means (K=3) on ~10,366 conflicts observed by drone
# on the Juyuanzhou cross-river bridge confluence area. NOTE: their indicator is
# the deceleration a driver ACTUALLY APPLIED, which is what we measure here. It
# is NOT DRAC (the deceleration a follower WOULD NEED). Do not interchange them.
DECEL_MINOR    = 3.06   # m/s^2
DECEL_MODERATE = 5.36   # m/s^2
DECEL_SEVERE   = 8.04   # m/s^2
HARD_BRAKE_THRESHOLD = -DECEL_MINOR   # was -3.0 unsourced; now -3.06

# Lane Change Speed — lateral velocity, same source, same clustering. Requires
# SUMO's sublane model (--lateral-resolution), which Bridge_simulation sets.
LCS_MINOR    = 1.13   # m/s
LCS_MODERATE = 2.07   # m/s
LCS_SEVERE   = 3.45   # m/s

HALTING_SPEED = 0.1    # m/s, SUMO's definition of a halting vehicle

# Mass for the DeltaV severity estimate, kg by vType id. SUMO vehicles carry no
# mass, so these are SUMO's own documented per-vClass defaults
# (https://sumo.dlr.de/docs/Vehicle_Type_Parameter_Defaults.html):
#   passenger 1500 · taxi 1500 · delivery 5000 · truck 4500 · bus 12000 ·
#   coach 25000
#
# TWO CORRECTIONS were applied to the raw defaults, both flagged in
# Factor_Table.md section 4c:
#   ShortBus is declared vClass="coach" (25 t) and LongBus vClass="bus" (12 t),
#   which would make the short bus twice the mass of the long one. The values
#   below follow the vehicle names, not the vClass declarations.
#   metrobus has length 18.5 m — an articulated vehicle — so it takes the coach
#   figure rather than the 12 t default for a rigid 12 m bus.
# If you would rather keep SUMO's raw defaults, set ShortBus 25000, LongBus
# 12000, metrobus 12000 and say so in the thesis.
VEHICLE_MASS = {
    'Car':      1500.0,
    'Car_AV':   1500.0,     # same vehicle, different controller
    'taxi':     1500.0,
    'taxi_AV':  1500.0,     # same vehicle, different controller
    'Van':      1500.0,     # vClass unset -> passenger. Set vClass="delivery"
                            # in the route file if 5000 kg is intended.
    'truck':    4500.0,
    'ShortBus': 12000.0,    # SUMO 'bus' figure
    'LongBus':  25000.0,    # SUMO 'coach' figure
    'metrobus': 25000.0,    # articulated, 18.5 m
}
DEFAULT_MASS = 1500.0

# Spatial resolution for the conflict profile along the section. Wang et al.
# (2025) divide each lane into 50 m sections for their conflict heat maps and
# find a "first increase, then decrease, then increase again" pattern along a
# continuous merging area. Same bin size here so the two are comparable.
SECTION_LENGTH   = 50.0    # m

# The safety hierarchy, fixed in advance rather than chosen after seeing the
# results. TTC, MTTC and DRAC are the primary measures: each is computed from
# speeds, gaps and closing rates only, so none of them is affected by the
# assumed adverse-weather headway multiplier. Time headway is reported as a
# supporting measure, because the criterion THW < 1.5 s is a threshold on the
# same quantity the weather assumption multiplies — using it as the primary
# verdict under adverse weather would be judging an assumption by a measure
# built from it. PSD and PICUD are exposure-type indicators, reported but never
# the verdict.
PRIMARY_CRITERIA = frozenset({'TTC', 'MTTC', 'DRAC'})

_CONF_NAME = {'any': 'Any', 'primary': 'Primary'}

# How long a pair must be clear of a criterion before the next time it meets
# that criterion counts as a NEW episode. A modelling choice, not a literature
# value: it exists because a threshold crossing is not an event, and a pair
# hovering on a threshold would otherwise register one episode per timestep.
EPISODE_MIN_CLEAR_S = 3.0

LEADER_RANGE     = 100.0   # m, how far ahead to look for a leader
ANALYSIS_EDGES   = None    # None = whole network; set by Bridge_simulation
HEAVY_VTYPES     = set()   # vType ids counted as heavy
BUS_VTYPES       = set()   # subset of the above that are buses
TRUCK_VTYPES     = set()   # subset of the above that are trucks
LCV_VTYPES       = set()   # light commercial: car-like, NOT counted as large
AV_VTYPES        = set()   # automated vehicle types, set by Bridge_simulation
POSTED_SPEED_MS  = None    # m/s, for the speed-limit compliance measure
N_LANES          = 3       # lanes on the analysis section

WRITE_RAW = False          # per-pair-per-step CSV: millions of rows. Off.


# Lateral speed is only meaningful under SUMO's sublane model, which
# Bridge_simulation enables with --lateral-resolution. The constant has been
# named VAR_SPEED_LAT for a long time, but resolve it defensively so an older or
# newer TraCI cannot break the run — if it is missing, the Lane Change Speed
# outputs are simply left blank and everything else still works.
_VAR_SPEED_LAT = getattr(tc, 'VAR_SPEED_LAT', None)


def bind(traci_module, constants_module):
    """Use the same backend as Bridge_simulation (traci or libsumo)."""
    global traci, tc, _VAR_SPEED_LAT
    traci, tc = traci_module, constants_module
    _VAR_SPEED_LAT = getattr(tc, 'VAR_SPEED_LAT', None)


def configure(**kw):
    """Let Bridge_simulation push its settings in so the two files agree."""
    g = globals()
    for k, v in kw.items():
        if k in g:
            g[k] = v


def compute_pair_metrics(gap, follower_speed, leader_speed,
                         follower_decel, leader_decel, leader_length=5.0,
                         follower_accel=0.0, leader_accel=0.0,
                         follower_mass=None, leader_mass=None):
    """
    The Stage 2 surrogate safety measures for one follower-leader pair.
    Pure function — no TraCI calls, so each formula can be checked on its own.

      TTC    gap / closing speed
      MTTC   as TTC but including relative ACCELERATION, so a pair that is
             closing while also braking is treated differently from one
             closing at constant speed (Ozbay et al.)
      THW    time headway  = gap / follower speed
      DHW    distance headway = gap + leader length
      DRAC   deceleration the follower needs to avoid the crash
      PICUD  distance left over after both vehicles brake to a stop
      PSD    remaining distance / minimum stopping distance; below 1 the
             follower cannot stop in the space available
      CPI    flagged when DRAC exceeds what the follower can actually brake at
      DeltaS speed differential between the two vehicles
      DeltaV velocity change in an inelastic collision — a SEVERITY measure,
             not a proximity one, which is why it needs masses
    """
    delta_v = follower_speed - leader_speed        # DeltaS, the differential

    thw  = round(gap / follower_speed, 3) if follower_speed > 0.5 else None
    ttc  = round(gap / delta_v, 3) if delta_v > 0.1 else None
    drac = round(delta_v ** 2 / (2 * gap), 3) if (delta_v > 0.1 and gap > 0.1) else None
    dhw  = round(gap + leader_length, 3)

    # ── MTTC: smallest positive root of  0.5*da*t^2 + dv*t - gap = 0 ─────────
    mttc = None
    da = follower_accel - leader_accel
    if abs(da) < 1e-6:
        mttc = ttc                                  # no relative acceleration
    else:
        disc = delta_v ** 2 + 2 * da * gap
        if disc >= 0:
            r = math.sqrt(disc)
            roots = [(-delta_v + r) / da, (-delta_v - r) / da]
            pos = [x for x in roots if x > 0]
            if pos:
                mttc = round(min(pos), 3)

    # ── PICUD ────────────────────────────────────────────────────────────────
    picud = None
    if follower_decel > 0 and leader_decel > 0:
        picud = round(gap
                      + leader_speed ** 2 / (2 * leader_decel)
                      - follower_speed ** 2 / (2 * follower_decel)
                      - follower_speed * REACTION_TIME, 3)

    # ── PSD ──────────────────────────────────────────────────────────────────
    psd = None
    if follower_decel > 0 and follower_speed > 0.5:
        msd = follower_speed ** 2 / (2 * follower_decel)   # stopping distance
        if msd > 0:
            psd = round(gap / msd, 3)

    # ── DeltaV, inelastic two-body collision ─────────────────────────────────
    dv_sev = None
    if delta_v > 0:
        mf = follower_mass if follower_mass else DEFAULT_MASS
        ml = leader_mass if leader_mass else DEFAULT_MASS
        dv_sev = round(ml / (mf + ml) * delta_v, 3)

    return {
        'gap': round(gap, 3), 'DHW': dhw, 'time_headway': thw,
        'DeltaS': round(delta_v, 3), 'DeltaV': dv_sev,
        'TTC': ttc, 'MTTC': mttc, 'DRAC': drac, 'PICUD': picud, 'PSD': psd,
        'conflict_TTC':     ttc   is not None and 0 < ttc < TTC_THRESHOLD,
        'conflict_MTTC':    mttc  is not None and 0 < mttc < MTTC_THRESHOLD,
        'conflict_DRAC':    drac  is not None and drac > DRAC_THRESHOLD,
        # Sensitivity threshold, counted in the same pass so the alternative
        # never requires a second simulation matrix (supervisor's instruction).
        'conflict_DRAC_ALT': drac is not None and drac > DRAC_THRESHOLD_ALT,
        'conflict_HEADWAY': thw   is not None and thw < HEADWAY_THRESHOLD,
        'conflict_PICUD':   picud is not None and picud < PICUD_THRESHOLD,
        'conflict_PSD':     psd   is not None and psd < PSD_THRESHOLD,
        # CPI: the follower needs to brake harder than it physically can
        'conflict_CPI':     (drac is not None and follower_decel > 0
                             and drac > follower_decel),
    }


class _Totals:
    """Running totals for one measurement window."""

    def __init__(self):
        self.vehs = set()
        self.steps = 0
        self.veh_steps = 0
        self.dist = 0.0

        # speed
        self.speed = self.speed_sq = 0.0
        self.over_limit = 0

        # acceleration
        self.accel = self.accel_sq = 0.0
        self.accel_n = 0
        self.hard_brakes = 0
        self.max_decel = 0.0
        self.jerk = 0.0
        self.jerk_n = 0
        self.jerk_events = 0
        # graded braking severity (Wang et al. 2025)
        self.decel_minor = 0
        self.decel_moderate = 0
        self.decel_severe = 0
        # lane-change conflict severity, from lateral speed (same source)
        self.lcs_sum = 0.0
        self.lcs_n = 0
        self.lcs_max = 0.0
        self.lcs_minor = 0
        self.lcs_moderate = 0
        self.lcs_severe = 0
        self.max_jerk = 0.0

        # composition
        self.heavy_steps = self.bus_steps = self.truck_steps = 0
        # measured automated-vehicle exposure, so the realised penetration can
        # be checked against the specified one exactly as the heavy share is
        self.av_steps = 0
        self.av_speed = 0.0
        self.heavy_speed = 0.0
        self.heavy_lane = {}
        # all vehicles, not just heavy — answers "does one lane become
        # artificially overloaded", which a heavy-only share cannot
        self.veh_lane = {}
        self.veh_lane_speed = {}
        self.lane_changes = 0

        # section state
        self.occupancy = 0.0
        self.occ_n = 0
        self.halting = 0.0
        self.halting_max = 0
        self.lane_range = 0.0
        self.lane_std = 0.0
        self.lane_n = 0

        # delay / throughput
        self.time_loss = {}
        self.arrived = 0
        # breakdown indicators: SUMO teleports a vehicle that has been stuck
        # (waiting longer than --time-to-teleport, default 300 s) or that is
        # jammed on a junction. A non-zero count means the network deadlocked,
        # not that the strategy was merely slow.
        self.teleports = 0
        self.collisions = 0

        # pairs
        self.pairs = 0
        self.gap = self.dhw = 0.0
        self.sum = {'thw': 0.0, 'ttc': 0.0, 'mttc': 0.0, 'drac': 0.0,
                    'picud': 0.0, 'psd': 0.0, 'ds': 0.0, 'dv': 0.0}
        self.n   = {'thw': 0,   'ttc': 0,   'mttc': 0,   'drac': 0,
                    'picud': 0,  'psd': 0,   'ds': 0,    'dv': 0}
        self.crit_ttc = []
        self.tet = 0.0          # time exposed to TTC below the threshold
        self.tit = 0.0          # time integrated TTC
        self.drac_alt = 0
        self.drac_alt_ep = 0
        self.prev_drac_alt = {}
        # 'primary' is the UNION of the three measures that carry the safety
        # verdict — the TTC, MTTC and DRAC conflict episodes. A union, not a
        # sum: an interaction that meets two of the three criteria is one
        # episode, not two, so the same near-miss is never counted twice. They are proximity/severity measures
        # computed from speeds and gaps, and are independent of the desired
        # time headway, so an assumption about tau cannot move them.
        # 'any' is the union of all seven and is reported for completeness
        # only: PSD and PICUD fire during ordinary following at their
        # definitional thresholds and dominate it.
        self.conf = {'TTC': 0, 'MTTC': 0, 'DRAC': 0, 'HEADWAY': 0,
                     'PICUD': 0, 'PSD': 0, 'CPI': 0,
                     'primary': 0, 'any': 0}
        # discrete episodes: counted once when a conflict starts, and not
        # again until the pair has been clear of that criterion for
        # EPISODE_MIN_CLEAR_S. Without the clear-time requirement a pair
        # sitting exactly on a threshold flips across it on alternating
        # timesteps and every flip is counted as a new episode — which is what
        # inflated PSD under the uniform speed cap.
        self.episode = dict.fromkeys(self.conf, 0)
        # the same count WITHOUT the clear-time requirement, kept so the size
        # of the flicker is visible instead of silently corrected
        self.episode_raw = dict.fromkeys(self.conf, 0)
        self.last_active = {}   # (pair_key, criterion) -> step it was last on
        self.prev_active = {}   # pair_key -> criteria active last step
        self.curr_active = {}   # pair_key -> criteria active this step

        # insertion backlog: vehicles the demand asked for that the network
        # could not accept. Throughput alone cannot distinguish "the strategy
        # moved fewer vehicles" from "the strategy never let them in".
        self.pending = 0
        self.pending_max = 0
        self.departed = 0
        # where conflict episodes begin
        self.conf_lane = [0] * N_LANES
        self.conf_section = {}  # 50 m bin index -> episode count

    # ── per step ─────────────────────────────────────────────────────────────
    def add_section(self, occupancy, halting, lane_speeds):
        # called once per step, AFTER every pair for that step has been added,
        # so this is the step boundary: what was active now becomes "last step"
        self.prev_active, self.curr_active = self.curr_active, {}
        self.steps += 1
        if self.steps % 600 == 0 and self.last_active:
            cut = self.steps - 60
            self.last_active = {k: v for k, v in self.last_active.items()
                                if v >= cut}
        self.occupancy += occupancy
        self.occ_n += 1
        self.halting += halting
        self.halting_max = max(self.halting_max, halting)
        if len(lane_speeds) >= 2:
            vals = list(lane_speeds.values())
            self.lane_range += max(vals) - min(vals)
            m = sum(vals) / len(vals)
            self.lane_std += math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))
            self.lane_n += 1

    def add_vehicle(self, vid, speed, accel, lane, kind, time_loss, step_length,
                    jerk=None, lat_speed=None, av=False):
        self.vehs.add(vid)
        if av:
            self.av_steps += 1
            self.av_speed += speed
        self.speed    += speed
        self.speed_sq += speed * speed
        self.veh_steps += 1
        self.dist += speed * step_length
        if POSTED_SPEED_MS and speed > POSTED_SPEED_MS:
            self.over_limit += 1

        if accel is not None:
            self.accel    += accel
            self.accel_sq += accel * accel
            self.accel_n  += 1
            if accel <= HARD_BRAKE_THRESHOLD:
                self.hard_brakes += 1
            self.max_decel = min(self.max_decel, accel)
            # Graded severity, Wang et al. (2025). Bands are exclusive, so the
            # three counts sum to the total number of braking events.
            d = -accel
            if d >= DECEL_SEVERE:
                self.decel_severe += 1
            elif d >= DECEL_MODERATE:
                self.decel_moderate += 1
            elif d >= DECEL_MINOR:
                self.decel_minor += 1

        if jerk is not None:
            self.jerk += abs(jerk)
            self.jerk_n += 1
            self.max_jerk = max(self.max_jerk, abs(jerk))
            if jerk >= JERK_THRESHOLD_POS or jerk <= JERK_THRESHOLD_NEG:
                self.jerk_events += 1

        if lat_speed is not None:
            a = abs(lat_speed)
            self.lcs_sum += a
            self.lcs_n += 1
            self.lcs_max = max(self.lcs_max, a)
            # Lane-change conflict severity, same source and clustering
            if a >= LCS_SEVERE:
                self.lcs_severe += 1
            elif a >= LCS_MODERATE:
                self.lcs_moderate += 1
            elif a >= LCS_MINOR:
                self.lcs_minor += 1

        if time_loss is not None:
            self.time_loss[vid] = time_loss     # cumulative; keep the latest

        if lane >= 0:
            self.veh_lane[lane] = self.veh_lane.get(lane, 0) + 1
            self.veh_lane_speed[lane] = self.veh_lane_speed.get(lane, 0.0) + speed

        if kind:                                 # 'bus' | 'truck' | 'heavy'
            self.heavy_steps += 1
            self.heavy_speed += speed
            if kind == 'bus':
                self.bus_steps += 1
            elif kind == 'truck':
                self.truck_steps += 1
            if lane >= 0:
                self.heavy_lane[lane] = self.heavy_lane.get(lane, 0) + 1

    def add_pair(self, m, step_length, pair_key=None, lane=None, pos=None):
        self.pairs += 1
        self.gap += m['gap']
        self.dhw += m['DHW']
        for key, field in (('thw', 'time_headway'), ('ttc', 'TTC'),
                           ('mttc', 'MTTC'), ('drac', 'DRAC'),
                           ('picud', 'PICUD'), ('psd', 'PSD'),
                           ('ds', 'DeltaS'), ('dv', 'DeltaV')):
            v = m[field]
            if v is not None:
                self.sum[key] += abs(v) if key in ('ds', 'dv') else v
                self.n[key]   += 1
        if m['conflict_TTC']:
            self.crit_ttc.append(m['TTC'])
            # TET: time spent below the TTC threshold
            self.tet += step_length
            # TIT: integral of the reciprocal difference — weights a near miss
            # more heavily than a marginal one
            self.tit += (1.0 / m['TTC'] - 1.0 / TTC_THRESHOLD) * step_length
        # ── two ways of counting ─────────────────────────────────────────────
        # conf[]    : one count per pair PER TIMESTEP. A conflict lasting 3 s
        #             counts 3. This is a TIME measure, so dividing it by
        #             vehicle-km mixes units: slow the traffic down and the
        #             count rises even if behaviour is unchanged.
        # episode[] : one count per CONTINUOUS EPISODE — counted on the step
        #             the conflict begins and not again until it clears. This
        #             is the discrete event count, and it is the one to use
        #             per 100 veh-km.
        # Both are reported so the difference is visible rather than hidden.
        now_active = set()
        any_c = False
        if m.get('conflict_DRAC_ALT'):
            self.drac_alt += 1
            if pair_key is not None and not self.prev_drac_alt.get(pair_key):
                self.drac_alt_ep += 1
        if pair_key is not None:
            self.prev_drac_alt[pair_key] = bool(m.get('conflict_DRAC_ALT'))

        for k in ('TTC', 'MTTC', 'DRAC', 'HEADWAY', 'PICUD', 'PSD', 'CPI'):
            if m[f'conflict_{k}']:
                self.conf[k] += 1
                now_active.add(k)
                any_c = True
        if now_active & PRIMARY_CRITERIA:
            self.conf['primary'] += 1
            now_active.add('primary')
        if any_c:
            self.conf['any'] += 1
            now_active.add('any')

        if pair_key is not None:
            was = self.prev_active.get(pair_key, ())
            clear = max(1, int(round(EPISODE_MIN_CLEAR_S / step_length)))
            for k in now_active:
                if k not in was:
                    self.episode_raw[k] += 1
                last = self.last_active.get((pair_key, k))
                if last is None or self.steps - last > clear:
                    self.episode[k] += 1
                    # where the episode STARTED — the spatial question
                    if k == 'any':
                        if lane is not None and 0 <= lane < N_LANES:
                            self.conf_lane[lane] += 1
                        if pos is not None:
                            b = int(pos // SECTION_LENGTH)
                            self.conf_section[b] = self.conf_section.get(b, 0) + 1
                self.last_active[(pair_key, k)] = self.steps
            if now_active:
                self.curr_active[pair_key] = now_active

    def section_profile(self, scenario_id, window):
        """Conflict episodes per 50 m along the section, one row per bin.

        Wang et al. (2025) found a 'first increase, then decrease, then
        increase again' pattern along a continuous merging area, with the worst
        conflicts where ramps join. This is the same view for our deck, and it
        is what shows WHERE a sign should be placed rather than only whether it
        helps.
        """
        if not self.conf_section:
            return []
        top = max(self.conf_section)
        return [{
            'Scenario': scenario_id,
            'Window': window,
            'From (m)': int(i * SECTION_LENGTH),
            'To (m)': int((i + 1) * SECTION_LENGTH),
            'Conflict Episodes': self.conf_section.get(i, 0),
        } for i in range(top + 1)]

    # ── output ───────────────────────────────────────────────────────────────
    def result(self, scenario, heavy_labels, window, lane_km):
        vs, pc = max(1, self.veh_steps), max(1, self.pairs)
        st = max(1, self.steps)
        veh_km = self.dist / 1000.0
        mean_speed = self.speed / vs
        var = max(0.0, self.speed_sq / vs - mean_speed ** 2)

        def avg(k):
            return round(self.sum[k] / self.n[k], 3) if self.n[k] else ''

        def per100(x):
            return round(x / veh_km * 100, 3) if veh_km > 0 else ''

        acc_mean = self.accel / self.accel_n if self.accel_n else 0.0
        acc_var = (max(0.0, self.accel_sq / self.accel_n - acc_mean ** 2)
                   if self.accel_n else 0.0)

        row = {
            # ── scenario ─────────────────────────────────────────────────────
            'Scenario':               scenario['id'],
            'Demand Level (%)':       int(round(scenario['demand'] * 100)),
            'Heavy Level':            heavy_labels.get(
                                          scenario.get('large_mult',
                                                       scenario.get('heavy')),
                                          str(scenario.get('large_mult',
                                                           scenario.get('heavy')))),
            'Window':                 window,

            # ── traffic state ────────────────────────────────────────────────
            'Total Vehicles':         len(self.vehs),
            'Throughput (veh)':       self.arrived,
            'Inserted (veh)':         self.departed,
            'Pending Insertions (mean)': round(self.pending / st, 2) if st else '',
            'Pending Insertions (max)': self.pending_max,
            'Teleports':              self.teleports,
            'Collisions':             self.collisions,
            'Avg Speed (m/s)':        round(mean_speed, 3),
            'Speed Std (m/s)':        round(math.sqrt(var), 3),
            'Lane Speed Range (m/s)': (round(self.lane_range / self.lane_n, 3)
                                       if self.lane_n else ''),
            'Lane Speed Std (m/s)':   (round(self.lane_std / self.lane_n, 3)
                                       if self.lane_n else ''),
            'Over Limit Share':       (round(self.over_limit / vs, 4)
                                       if POSTED_SPEED_MS else ''),
            'Density (veh/km/lane)':  (round(self.veh_steps / st / lane_km, 3)
                                       if lane_km > 0 else ''),
            'Occupancy (%)':          round(self.occupancy / max(1, self.occ_n), 3),
            'Halting Vehicles (mean)': round(self.halting / st, 3),
            'Halting Vehicles (max)': self.halting_max,
            'Mean Time Loss (s)':     (round(sum(self.time_loss.values())
                                             / len(self.time_loss), 2)
                                       if self.time_loss else ''),

            # ── acceleration ─────────────────────────────────────────────────
            'Accel Std (m/s^2)':      round(math.sqrt(acc_var), 3) if self.accel_n else '',
            'MaxD (m/s^2)':           round(self.max_decel, 3),
            'Hard Braking per 100vkm': per100(self.hard_brakes),
            # graded braking severity — Wang et al. (2025)
            'Decel Minor per 100vkm':    per100(self.decel_minor),
            'Decel Moderate per 100vkm': per100(self.decel_moderate),
            'Decel Severe per 100vkm':   per100(self.decel_severe),
            'Decel Minor Count':    self.decel_minor,
            'Decel Moderate Count': self.decel_moderate,
            'Decel Severe Count':   self.decel_severe,
            'Avg |Jerk| (m/s^3)':     (round(self.jerk / self.jerk_n, 3)
                                       if self.jerk_n else ''),
            'Max |Jerk| (m/s^3)':     round(self.max_jerk, 3),
            'Jerk Events per 100vkm': per100(self.jerk_events),

            # ── composition ──────────────────────────────────────────────────
            'Heavy Share (obs)':      round(self.heavy_steps / vs, 4),
            # Realised AV share over the measured section. Compare it with the
            # specified penetration: the two differ for the same reason the
            # heavy share does, because the insertion backlog does not treat
            # every entry edge alike.
            'AV Share (obs)':         round(self.av_steps / vs, 4),
            'Avg AV Speed (m/s)':     (round(self.av_speed / self.av_steps, 3)
                                       if self.av_steps else ''),
            'Bus Share (obs)':        round(self.bus_steps / vs, 4),
            'Truck Share (obs)':      round(self.truck_steps / vs, 4),
            'Avg Heavy Speed (m/s)':  (round(self.heavy_speed / self.heavy_steps, 3)
                                       if self.heavy_steps else ''),
            'Lane Changes per 100vkm': per100(self.lane_changes),
            # Lane Change Speed — lateral velocity severity, Wang et al. (2025).
            # Blank if the sublane model is off or the TraCI constant is absent.
            'Avg LCS (m/s)':  (round(self.lcs_sum / self.lcs_n, 4)
                               if self.lcs_n else ''),
            'Max LCS (m/s)':  round(self.lcs_max, 3) if self.lcs_n else '',
            'LCS Minor per 100vkm':    per100(self.lcs_minor) if self.lcs_n else '',
            'LCS Moderate per 100vkm': per100(self.lcs_moderate) if self.lcs_n else '',
            'LCS Severe per 100vkm':   per100(self.lcs_severe) if self.lcs_n else '',

            # ── SSM ──────────────────────────────────────────────────────────
            'Avg Gap (m)':            round(self.gap / pc, 3),
            'Avg DHW (m)':            round(self.dhw / pc, 3),
            'Avg Time Headway (s)':   avg('thw'),
            'Avg TTC (s)':            avg('ttc'),
            'Avg MTTC (s)':           avg('mttc'),
            'Avg DRAC (m/s^2)':       avg('drac'),
            'Avg PICUD (m)':          avg('picud'),
            'Avg PSD':                avg('psd'),
            'Avg DeltaS (m/s)':       avg('ds'),
            'Avg DeltaV (m/s)':       avg('dv'),
            # 'Avg TTC' averages every approaching pair, including ones hundreds
            # of seconds apart. This one is the safety number.
            'Mean TTC in conflicts':  (round(sum(self.crit_ttc) / len(self.crit_ttc), 3)
                                       if self.crit_ttc else ''),
            'TET (s)':                round(self.tet, 2),
            'TIT (s)':                round(self.tit, 3),
            'TTC_Conflict_Count':     self.conf['TTC'],
            'MTTC_Conflict_Count':    self.conf['MTTC'],
            'DRAC_Conflict_Count':    self.conf['DRAC'],
            'DRAC_Threshold':         DRAC_THRESHOLD,
            'DRAC_ALT_Threshold':     DRAC_THRESHOLD_ALT,
            'DRAC_ALT_Conflict_Count': self.drac_alt,
            'DRAC_ALT_Episodes':      self.drac_alt_ep,
            'HEADWAY_Conflict_Count': self.conf['HEADWAY'],
            'PICUD_Conflict_Count':   self.conf['PICUD'],
            'PSD_Conflict_Count':     self.conf['PSD'],
            'CPI_Conflict_Count':     self.conf['CPI'],
            # CPI as its own proportion: the share of observed pairs where the
            # follower needed to brake harder than it physically can
            'CPI':                    round(self.conf['CPI'] / pc, 5),
            'Conflict_Any_Count':     self.conf['any'],
            'Veh-km':                 round(veh_km, 2),
        }

        # heavy-vehicle lane distribution — the number that answers whether a
        # heavy-vehicle lane restriction overloads one lane
        ht = max(1, self.heavy_steps)
        for i in range(N_LANES):
            row[f'Heavy Lane {i} Share'] = (round(self.heavy_lane.get(i, 0) / ht, 4)
                                            if self.heavy_steps else '')

        vt = sum(self.veh_lane.values())
        for i in range(N_LANES):
            n = self.veh_lane.get(i, 0)
            row[f'Lane {i} Share'] = round(n / vt, 4) if vt else ''
            row[f'Lane {i} Speed (m/s)'] = (
                round(self.veh_lane_speed.get(i, 0.0) / n, 3) if n else '')
        row['Lane Share Max'] = (round(max(self.veh_lane.values()) / vt, 4)
                                 if vt else '')
        row['Lane Imbalance'] = (
            round(max(self.veh_lane.values()) / vt - 1.0 / N_LANES, 4)
            if vt else '')

        # Raw counts rise with demand on their own, so only these rates can be
        # compared across volume levels. Use these as the model's target.
        for k in ('TTC', 'MTTC', 'DRAC', 'HEADWAY', 'PICUD', 'PSD', 'CPI', 'any'):
            row[f'{_CONF_NAME.get(k, k)} per 100vkm'] = per100(self.conf[k])
        # discrete episodes — the count that is safe to divide by veh-km
        for k in self.episode:
            name = _CONF_NAME.get(k, k)
            row[f'{name} Episodes'] = self.episode[k]
            row[f'{name} Episodes per 100vkm'] = per100(self.episode[k])
            # same count with no clear-time requirement: the ratio of the two
            # is how much of the episode count is threshold flicker
            row[f'{name} Episodes (flicker)'] = self.episode_raw[k]
            row[f'{name} Flicker Ratio'] = (
                round(self.episode_raw[k] / self.episode[k], 2)
                if self.episode[k] else '')
        # where episodes begin: lane, and the deepest 50 m section
        for i, c in enumerate(self.conf_lane):
            row[f'Conflict Lane {i} Episodes'] = c
            row[f'Conflict Lane {i} Share'] = (
                round(c / sum(self.conf_lane), 4) if sum(self.conf_lane) else '')
        if self.conf_section:
            worst = max(self.conf_section, key=self.conf_section.get)
            row['Worst Section (m)'] = f'{int(worst * SECTION_LENGTH)}-' \
                                       f'{int((worst + 1) * SECTION_LENGTH)}'
            row['Worst Section Episodes'] = self.conf_section[worst]
        row['DRAC ALT per 100vkm'] = per100(self.drac_alt)
        row['DRAC ALT Episodes per 100vkm'] = per100(self.drac_alt_ep)
        row['TET per 100vkm'] = per100(self.tet)
        row['TIT per 100vkm'] = per100(self.tit)
        return row


def _lane_km(conn, edges):
    """Total lane-kilometres of the analysis section, for density."""
    total = 0.0
    for e in edges:
        try:
            for i in range(conn.edge.getLaneNumber(e)):
                total += conn.lane.getLength(f'{e}_{i}')
        except Exception:
            pass
    return total / 1000.0


def _base_vtype(vtype):
    """The vehicle's original vType id.

    SUMO gives a vehicle a PRIVATE type the moment any vType attribute is set
    on it individually — setMaxSpeed, setTau and so on. From the TraCI docs:
    "the vehicle gets a new type (named 'typeid@vehid') and won't be affected
    by further changes to the original type". So getTypeID returns 'truck@f_1.3'
    instead of 'truck', and every lookup keyed on the type id silently misses.

    That is what made the heavy-vehicle share read 0.000 in S2 and S5 while S3,
    which only sets the lane-change mode (not a vType attribute), was unaffected.
    """
    return vtype.split('@', 1)[0] if vtype else vtype


def _is_av(vtype):
    """True when the vehicle's BASE type is one of the automated types."""
    return _base_vtype(vtype) in AV_VTYPES


def _kind(vtype):
    vtype = _base_vtype(vtype)
    if vtype in BUS_VTYPES:
        return 'bus'
    if vtype in TRUCK_VTYPES:
        return 'truck'
    if vtype in HEAVY_VTYPES:
        return 'heavy'
    return None


def run_ssm_engine(scenario, heavy_labels, analysis_start=0, analysis_end=None,
                   controller=None, step_length=1.0):
    """
    Run the simulation and compute the metrics.

    Returns (metrics, metrics_w):
        metrics   — everything up to analysis_end, including the warmup
        metrics_w — the analysis window only

    controller: object with .step(), called every simulation step. The engine
    owns the loop, so the VMS controller has to be stepped from here or the
    strategy is never applied.
    """
    total, window = _Totals(), _Totals()
    zone = set(ANALYSIS_EDGES) if ANALYSIS_EDGES else None
    subscribed, last_lane, kind_cache, last_accel = set(), {}, {}, {}
    av_cache = {}
    lane_km = 0.0

    raw = None
    if WRITE_RAW:
        raw = csv.DictWriter(
            open(f"raw_{scenario['id']}.csv", 'w', newline=''),
            fieldnames=['simTime', 'followerID', 'leaderID', 'gap', 'DHW',
                        'time_headway', 'DeltaS', 'DeltaV', 'TTC', 'MTTC',
                        'DRAC', 'PICUD', 'PSD'])
        raw.writeheader()

    while traci.simulation.getMinExpectedNumber() > 0:
        traci.simulationStep()
        t = traci.simulation.getTime()

        if controller is not None:
            controller.step()

        # Stop at the end of the analysis window. Everything past it is
        # unmeasured: the old code kept stepping until the network had drained,
        # which in a congested run means thousands of simulated seconds, and
        # hours of wall time, for no data at all.
        if analysis_end is not None and t > analysis_end:
            break

        if lane_km == 0.0 and zone:
            lane_km = _lane_km(traci, zone)

        buckets = (total, window) if t >= analysis_start else (total,)

        # ── section-level state: occupancy, queueing, throughput ─────────────
        occ, halt = 0.0, 0
        n_edges = 0
        for e in (zone or []):
            try:
                occ += traci.edge.getLastStepOccupancy(e)
                halt += traci.edge.getLastStepHaltingNumber(e)
                n_edges += 1
            except Exception:
                pass
        occ = (occ / n_edges * 100.0) if n_edges else 0.0
        try:
            arrived = traci.simulation.getArrivedNumber()
        except Exception:
            arrived = 0
        try:
            teleports = traci.simulation.getStartingTeleportNumber()
        except Exception:
            teleports = 0
        try:
            collisions = traci.simulation.getCollidingVehiclesNumber()
        except Exception:
            collisions = 0
        try:
            n_pending = len(traci.simulation.getPendingVehicles())
        except Exception:
            n_pending = 0
        try:
            departed = traci.simulation.getDepartedNumber()
        except Exception:
            departed = 0
        for b in buckets:
            b.arrived += arrived
            b.teleports += teleports
            b.collisions += collisions
            b.departed += departed
            b.pending += n_pending
            b.pending_max = max(b.pending_max, n_pending)

        ids = (traci.vehicle.getIDList() if zone is None else
               [v for e in zone for v in traci.edge.getLastStepVehicleIDs(e)])
        for vid in ids:
            if vid not in subscribed:
                wanted = [
                    tc.VAR_SPEED, tc.VAR_ACCELERATION, tc.VAR_ROAD_ID,
                    tc.VAR_LANE_INDEX, tc.VAR_TYPE, tc.VAR_DECEL,
                    tc.VAR_LENGTH, tc.VAR_TIMELOSS, tc.VAR_LANEPOSITION]
                if _VAR_SPEED_LAT is not None:
                    wanted.append(_VAR_SPEED_LAT)
                traci.vehicle.subscribe(vid, wanted)
                traci.vehicle.subscribeLeader(vid, LEADER_RANGE)
                subscribed.add(vid)

        res = traci.vehicle.getAllSubscriptionResults()

        # ── per-lane mean speed, for the lane-based speed difference ─────────
        lane_sum, lane_cnt = {}, {}

        for vid, r in res.items():
            if zone is not None and r.get(tc.VAR_ROAD_ID, '') not in zone:
                continue
            speed = r.get(tc.VAR_SPEED, 0.0)
            lane  = r.get(tc.VAR_LANE_INDEX, -1)

            if lane >= 0:
                lane_sum[lane] = lane_sum.get(lane, 0.0) + speed
                lane_cnt[lane] = lane_cnt.get(lane, 0) + 1

            kind = kind_cache.get(vid, 0)
            if kind == 0:
                kind = _kind(r.get(tc.VAR_TYPE, ''))
                kind_cache[vid] = kind
            is_av = av_cache.get(vid)
            if is_av is None:
                is_av = _is_av(r.get(tc.VAR_TYPE, ''))
                av_cache[vid] = is_av

            accel = r.get(tc.VAR_ACCELERATION)
            jerk = None
            if accel is not None and vid in last_accel:
                jerk = (accel - last_accel[vid]) / step_length
            if accel is not None:
                last_accel[vid] = accel

            lat = (r.get(_VAR_SPEED_LAT)
                   if _VAR_SPEED_LAT is not None else None)

            for b in buckets:
                b.add_vehicle(vid, speed, accel, lane, kind,
                              r.get(tc.VAR_TIMELOSS), step_length,
                              jerk=jerk, lat_speed=lat, av=is_av)

            prev = last_lane.get(vid)
            if prev is not None and prev != lane and lane >= 0:
                for b in buckets:
                    b.lane_changes += 1
            last_lane[vid] = lane

            # getLeader follows the route across lanes and edges, so pairs at
            # lane drops and junctions are not missed
            leader = r.get(tc.VAR_LEADER)
            if not leader or not leader[0] or leader[1] is None or leader[1] < 0:
                continue
            lid, gap = leader[0], leader[1]
            lr = res.get(lid)
            if lr is None:
                continue

            m = compute_pair_metrics(
                gap, speed, lr.get(tc.VAR_SPEED, 0.0),
                r.get(tc.VAR_DECEL, 4.5), lr.get(tc.VAR_DECEL, 4.5),
                lr.get(tc.VAR_LENGTH, 5.0),
                follower_accel=r.get(tc.VAR_ACCELERATION, 0.0) or 0.0,
                leader_accel=lr.get(tc.VAR_ACCELERATION, 0.0) or 0.0,
                follower_mass=VEHICLE_MASS.get(_base_vtype(r.get(tc.VAR_TYPE, ''))),
                leader_mass=VEHICLE_MASS.get(_base_vtype(lr.get(tc.VAR_TYPE, ''))))
            for b in buckets:
                b.add_pair(m, step_length, pair_key=(vid, lid),
                           lane=lane, pos=r.get(tc.VAR_LANEPOSITION))

            if raw is not None:
                # explicit None tests: `m['TTC'] or ''` blanks out values that
                # are exactly 0.0, which for PICUD is the critical case
                raw.writerow({
                    'simTime': t, 'followerID': vid, 'leaderID': lid,
                    'gap': m['gap'], 'DHW': m['DHW'], 'DeltaS': m['DeltaS'],
                    'time_headway': '' if m['time_headway'] is None else m['time_headway'],
                    'DeltaV': '' if m['DeltaV'] is None else m['DeltaV'],
                    'TTC':   '' if m['TTC']   is None else m['TTC'],
                    'MTTC':  '' if m['MTTC']  is None else m['MTTC'],
                    'DRAC':  '' if m['DRAC']  is None else m['DRAC'],
                    'PICUD': '' if m['PICUD'] is None else m['PICUD'],
                    'PSD':   '' if m['PSD']   is None else m['PSD'],
                })

        lane_speeds = {k: lane_sum[k] / lane_cnt[k] for k in lane_sum}
        for b in buckets:
            b.add_section(occ, halt, lane_speeds)

        live = set(res.keys())
        subscribed.intersection_update(live)
        for gone in [v for v in last_lane if v not in live]:
            del last_lane[gone]
            kind_cache.pop(gone, None)
            av_cache.pop(gone, None)
            last_accel.pop(gone, None)

    end = analysis_end if analysis_end is not None else 'end'
    win_row = window.result(scenario, heavy_labels,
                            f'{analysis_start}-{end}s', lane_km)
    # How long vehicles actually stay inside the signed section. This is what
    # decides whether openGap's hold duration can expire before a vehicle
    # leaves, so it is measured rather than assumed.
    if controller is not None:
        res_n = getattr(controller, 'res_n', 0)
        win_row['VMS Residence Max (s)'] = getattr(controller, 'res_max', '')
        win_row['VMS Residence Mean (s)'] = (
            round(getattr(controller, 'res_sum', 0.0) / res_n, 2)
            if res_n else '')
        win_row['VMS Gap Re-arms'] = getattr(controller, 'gap_rearms', '')
    # the 50 m conflict profile for the analysis window, attached out-of-band so
    # it does not widen the flat summary row that goes into the batch CSV
    win_row['_section_profile'] = window.section_profile(
        scenario['id'], f'{analysis_start}-{end}s')
    return (total.result(scenario, heavy_labels, f'0-{end}s incl. warmup', lane_km),
            win_row)


def write_summary_csv(results, filename='scenario_summary.csv'):
    """Saves summary metrics as a CSV file."""
    if not results:
        return
    with open(filename, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()),
                           extrasaction='ignore')
        w.writeheader()
        w.writerows(results)
    print(f"Engine Summary Table Generated and saved as: {filename}")


def append_summary_csv(row, filename='scenario_summary.csv'):
    """Appends one result row, writing the header if the file is new."""
    import os
    new = not os.path.exists(filename)
    with open(filename, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()), extrasaction='ignore')
        if new:
            w.writeheader()
        w.writerow(row)


def write_excel(sheets, filename, info=None):
    """Exports the metric sheets into a formatted Excel workbook."""
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, Alignment
        from openpyxl.utils import get_column_letter
    except ImportError:
        print('openpyxl not installed (pip install openpyxl) — writing CSV instead.')
        stem = filename.rsplit('.', 1)[0]
        for name, rows in sheets.items():
            write_summary_csv(rows, f"{stem}_{name.replace(' ', '_')}.csv")
        return

    wb = Workbook()
    wb.remove(wb.active)

    if info:
        ws = wb.create_sheet('Run info')
        ws.append(['Setting', 'Value'])
        ws['A1'].font = ws['B1'].font = Font(bold=True)
        for label, value in info:
            ws.append([label, str(value)])
        ws.column_dimensions['A'].width = 30
        ws.column_dimensions['B'].width = 60

    for name, rows in sheets.items():
        if not rows:
            continue
        ws = wb.create_sheet(name[:31])
        headers = list(rows[0].keys())
        ws.append(headers)
        for c in range(1, len(headers) + 1):
            cell = ws.cell(row=1, column=c)
            cell.font = Font(bold=True)
            cell.alignment = Alignment(horizontal='center', vertical='center',
                                       wrap_text=True)
        for r in rows:
            ws.append([r.get(h, '') for h in headers])

        ws.freeze_panes = 'B2'
        ws.auto_filter.ref = ws.dimensions
        for i, h in enumerate(headers, start=1):
            longest = max([len(str(h))] + [len(str(r.get(h, ''))) for r in rows])
            ws.column_dimensions[get_column_letter(i)].width = \
                min(max(longest + 2, 10), 26)
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                if isinstance(cell.value, float):
                    cell.number_format = '0.000'

    wb.save(filename)
    print(f"Results saved as Excel workbook: {filename}")
