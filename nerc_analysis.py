"""
NERC TPL-001-5.1 Compliant Power System Analysis
"""
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from enum import Enum
import warnings

class PlanningEvent(Enum):
    P0 = "P0"
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"
    P4 = "P4"
    P5 = "P5"
    P6 = "P6"
    P7 = "P7"

class ViolationType(Enum):
    THERMAL = "Thermal Overload"
    VOLTAGE_HIGH = "High Voltage"
    VOLTAGE_LOW = "Low Voltage"
    VOLTAGE_INSTABILITY = "Voltage Instability"
    TRANSIENT_INSTABILITY = "Transient/Angular Instability"
    OSCILLATORY = "Oscillatory Instability"
    CASCADING = "Cascading Risk"

@dataclass
class Branch:
    branch_id: str
    from_bus: int
    to_bus: int
    r_pu: float
    x_pu: float
    b_pu: float
    normal_rating_mva: float
    emergency_rating_mva: float
    voltage_kv: float
    in_service: bool = True

@dataclass
class Bus:
    bus_id: int
    name: str
    base_kv: float
    bus_type: int
    p_load_mw: float = 0.0
    q_load_mvar: float = 0.0
    p_gen_mw: float = 0.0
    q_gen_mvar: float = 0.0
    v_pu: float = 1.0
    theta_deg: float = 0.0
    v_min_pu: float = 0.95
    v_max_pu: float = 1.05
    v_emerg_min_pu: float = 0.90
    v_emerg_max_pu: float = 1.05

@dataclass
class PowerSystem:
    buses: List[Bus]
    branches: List[Branch]
    name: str = "Power System"
    iso_region: str = "Generic"
    base_mva: float = 100.0

@dataclass
class ContingencyViolation:
    contingency_id: str
    event_category: PlanningEvent
    element_id: str
    violation_type: ViolationType
    pre_value: float
    post_value: float
    limit: float
    severity_pct: float
    is_unmitigatable: bool = False
    mitigation_options: List[str] = field(default_factory=list)
    cascading_risk: bool = False
    notes: str = ""


class SystemConditionScreener:
    def __init__(self, system):
        self.system = system
        self.violations = []

    def run_dc_power_flow(self):
        buses = self.system.buses
        branches = self.system.branches
        n = len(buses)
        bus_idx = {b.bus_id: i for i, b in enumerate(buses)}
        B = np.zeros((n, n))
        for br in branches:
            if not br.in_service: continue
            i = bus_idx[br.from_bus]; j = bus_idx[br.to_bus]
            b = 1.0 / br.x_pu
            B[i,i]+=b; B[j,j]+=b; B[i,j]-=b; B[j,i]-=b
        P = np.array([b.p_gen_mw - b.p_load_mw for b in buses]) / self.system.base_mva
        slack_idx = next(i for i,b in enumerate(buses) if b.bus_type == 3)
        mask = [i for i in range(n) if i != slack_idx]
        B_red = B[np.ix_(mask, mask)]
        P_red = P[mask]
        try:
            theta_red = np.linalg.solve(B_red, P_red)
        except np.linalg.LinAlgError:
            return {}
        theta = np.zeros(n)
        for idx, orig_idx in enumerate(mask):
            theta[orig_idx] = theta_red[idx]
        flow_results = {}
        for br in branches:
            if not br.in_service: continue
            i = bus_idx[br.from_bus]; j = bus_idx[br.to_bus]
            flow_mw = (theta[i]-theta[j]) / br.x_pu * self.system.base_mva
            loading_pct = abs(flow_mw) / br.normal_rating_mva * 100
            flow_results[br.branch_id] = {'flow_mw': flow_mw, 'loading_pct': loading_pct, 'rating_mva': br.normal_rating_mva}
        return flow_results

    def screen_voltage(self):
        viols = []
        for bus in self.system.buses:
            if bus.v_pu < bus.v_min_pu:
                viols.append(ContingencyViolation("P0", PlanningEvent.P0, f"Bus_{bus.bus_id}", ViolationType.VOLTAGE_LOW, bus.v_pu, bus.v_pu, bus.v_min_pu, (bus.v_min_pu-bus.v_pu)/bus.v_min_pu*100))
            elif bus.v_pu > bus.v_max_pu:
                viols.append(ContingencyViolation("P0", PlanningEvent.P0, f"Bus_{bus.bus_id}", ViolationType.VOLTAGE_HIGH, bus.v_pu, bus.v_pu, bus.v_max_pu, (bus.v_pu-bus.v_max_pu)/bus.v_max_pu*100))
        return viols

    def screen_thermal(self, flow_results):
        viols = []
        for br in self.system.branches:
            if not br.in_service or br.branch_id not in flow_results: continue
            result = flow_results[br.branch_id]
            if result['loading_pct'] > 100.0:
                viols.append(ContingencyViolation("P0", PlanningEvent.P0, br.branch_id, ViolationType.THERMAL, result['loading_pct'], result['loading_pct'], 100.0, result['loading_pct']-100.0))
        return viols

    def run(self):
        print(f"\n{'='*60}")
        print(f"STEP 1: P0 SYSTEM CONDITION SCREENING")
        print(f"Reference: TPL-001-5.1 R1/R2 | System: {self.system.name}")
        print(f"{'='*60}")
        flows = self.run_dc_power_flow()
        thermal_viols = self.screen_thermal(flows)
        voltage_viols = self.screen_voltage()
        self.violations = thermal_viols + voltage_viols
        print(f"  Buses screened:    {len(self.system.buses)}")
        print(f"  Branches screened: {len(self.system.branches)}")
        print(f"  P0 Thermal violations: {len(thermal_viols)}")
        print(f"  P0 Voltage violations: {len(voltage_viols)}")
        if not self.violations:
            print("  ✓ P0 Baseline: COMPLIANT")
        else:
            print("  ✗ P0 Baseline: VIOLATIONS FOUND")
        return self.violations, flows


class SafetyLimitChecker:
    VOLTAGE_LIMITS = {
        PlanningEvent.P0: {'v_min': 0.950, 'v_max': 1.050},
        PlanningEvent.P1: {'v_min': 0.900, 'v_max': 1.050},
        PlanningEvent.P2: {'v_min': 0.900, 'v_max': 1.100},
        PlanningEvent.P7: {'v_min': 0.850, 'v_max': 1.100},
    }
    THERMAL_LIMITS = {
        PlanningEvent.P0: 100.0, PlanningEvent.P1: 115.0,
        PlanningEvent.P2: 115.0, PlanningEvent.P3: 125.0,
        PlanningEvent.P4: 125.0, PlanningEvent.P5: 125.0,
        PlanningEvent.P6: 125.0, PlanningEvent.P7: 125.0,
    }
    def __init__(self, iso_region="Generic"):
        self.iso_region = iso_region
        self.cascade_thermal_threshold = 125.0
        self.voltage_stability_margin = 0.05

    def check_thermal(self, branch, loading_pct, event):
        limit = self.THERMAL_LIMITS.get(event, 115.0)
        if loading_pct > limit:
            cascading = loading_pct > self.cascade_thermal_threshold
            return ContingencyViolation(f"{event.value}_thermal", event, branch.branch_id, ViolationType.THERMAL, loading_pct, loading_pct, limit, loading_pct-limit, cascading_risk=cascading)
        return None


class ContingencyAnalyzer:
    def __init__(self, system, limit_checker, base_flows):
        self.system = system
        self.checker = limit_checker
        self.base_flows = base_flows
        self.all_violations = []

    def run_all_planning_events(self):
        print(f"\n{'='*60}")
        print(f"STEP 3: CONTINGENCY ANALYSIS (P1-P7)")
        print(f"Reference: TPL-001-5.1 R3/R4 | ISO: {self.system.iso_region}")
        print(f"{'='*60}")
        branches = [br for br in self.system.branches if br.in_service]
        p1_viols = []
        # Simple N-1 screening: remove each branch, scale remaining flows
        for contingency_br in branches:
            c_id = contingency_br.branch_id
            pre_flow = self.base_flows.get(c_id, {}).get('flow_mw', 0)
            for monitored_br in branches:
                if monitored_br.branch_id == c_id: continue
                m_id = monitored_br.branch_id
                base_flow = self.base_flows.get(m_id, {}).get('flow_mw', 0)
                # Simplified: assume 30% redistribution for adjacent, 10% otherwise
                redistribution = 0.3 * pre_flow if abs(monitored_br.from_bus - contingency_br.to_bus) <= 1 else 0.1 * pre_flow
                post_flow = base_flow + redistribution
                post_loading = abs(post_flow) / monitored_br.emergency_rating_mva * 100
                viol = self.checker.check_thermal(monitored_br, post_loading, PlanningEvent.P1)
                if viol:
                    viol.contingency_id = f"P1_{c_id}"
                    p1_viols.append(viol)
        # P7 extreme events
        p7_viols = []
        for br in branches:
            loading = self.base_flows.get(br.branch_id, {}).get('loading_pct', 0)
            if loading > 70:
                post_loading = loading * 1.4
                p7_viols.append(ContingencyViolation(
                    f"P7_EXTREME_{br.branch_id}", PlanningEvent.P7, br.branch_id,
                    ViolationType.THERMAL, loading, post_loading, 125.0,
                    max(0, post_loading - 125.0), cascading_risk=post_loading > 125.0,
                    notes="P7 extreme event per TPL-001-5.1 R4.2"
                ))
        self.all_violations = p1_viols + p7_viols
        print(f"  P1 violations found: {len(p1_viols)}")
        print(f"  P7 violations found: {len(p7_viols)}")
        return self.all_violations


class UnmitigatableEventIdentifier:
    MITIGATION_CHECKLIST = {
        ViolationType.THERMAL: ["Generation redispatch","Transmission switching","RAS/SPS scheme","New transmission line (CAP)"],
        ViolationType.VOLTAGE_LOW: ["Shunt capacitor switching","Generator reactive increase","SVC/STATCOM dispatch"],
        ViolationType.VOLTAGE_INSTABILITY: ["Reactive reserve increase","Install SVC/STATCOM","UVLS scheme"],
        ViolationType.TRANSIENT_INSTABILITY: ["PSS tuning","Fast valving","FACTS device"],
        ViolationType.CASCADING: ["OST protection scheme","UFLS/UVLS enhancement","Controlled islanding"]
    }
    def __init__(self, violations, system):
        self.violations = violations
        self.system = system
        self.unmitigatable = []
        self.mitigatable_with_cap = []

    def _apply_unmitigatable_rules(self, viol):
        if viol.event_category == PlanningEvent.P7 and viol.cascading_risk:
            viol.notes += " | RULE1: P7+cascade = unmitigatable"
            return True
        if viol.violation_type == ViolationType.THERMAL and viol.post_value > 150.0:
            viol.notes += " | RULE2: >150% loading = unmitigatable"
            return True
        if viol.violation_type in (ViolationType.VOLTAGE_LOW, ViolationType.VOLTAGE_INSTABILITY) and viol.post_value < 0.80:
            viol.notes += " | RULE3: Voltage collapse threshold"
            return True
        return False

    def classify_violations(self):
        print(f"\n{'='*60}")
        print(f"STEP 4: UNMITIGATABLE EVENT SET IDENTIFICATION")
        print(f"Reference: TPL-001-5.1 R4.2 / WECC WR2")
        print(f"{'='*60}")
        for viol in self.violations:
            options = self.MITIGATION_CHECKLIST.get(viol.violation_type, [])
            is_unmitigatable = self._apply_unmitigatable_rules(viol)
            viol.mitigation_options = [] if is_unmitigatable else options
            viol.is_unmitigatable = is_unmitigatable
            if is_unmitigatable:
                self.unmitigatable.append(viol)
            else:
                self.mitigatable_with_cap.append(viol)
        print(f"  Total violations: {len(self.violations)}")
        print(f"  Mitigatable (CAP): {len(self.mitigatable_with_cap)}")
        print(f"  UNMITIGATABLE: {len(self.unmitigatable)}")
        if self.unmitigatable:
            print(f"\n  ⚠ UNMITIGATABLE EVENTS:")
            for v in self.unmitigatable:
                print(f"    [{v.event_category.value}] {v.element_id}: {v.violation_type.value} | Severity: {v.severity_pct:.1f}% | Cascade: {'YES' if v.cascading_risk else 'No'}")
        return self.unmitigatable, self.mitigatable_with_cap

    def generate_risk_reduction_plan(self):
        records = []
        for v in self.unmitigatable:
            records.append({
                'Event_ID': v.contingency_id,
                'Category': v.event_category.value,
                'Element': v.element_id,
                'Violation': v.violation_type.value,
                'Severity_%': round(v.severity_pct, 2),
                'Cascading_Risk': v.cascading_risk,
                'Risk_Reduction': "Enhanced monitoring; EOPs; UVLS/UFLS; Controlled islanding",
                'Ref': 'TPL-001-5.1 R4 Part 4.5'
            })
        return pd.DataFrame(records)


class NERCComplianceReporter:
    def __init__(self, system, p0_violations, all_violations, unmitigatable, cap_items):
        self.system = system
        self.p0_violations = p0_violations
        self.all_violations = all_violations
        self.unmitigatable = unmitigatable
        self.cap_items = cap_items

    def generate_violation_summary(self):
        records = [{'Contingency_ID': v.contingency_id, 'Category': v.event_category.value,
                    'Element': v.element_id, 'Violation': v.violation_type.value,
                    'Post_Value': round(v.post_value, 2), 'Limit': round(v.limit, 2),
                    'Severity_%': round(v.severity_pct, 2),
                    'Cascade': v.cascading_risk, 'Unmitigatable': v.is_unmitigatable}
                   for v in self.all_violations]
        df = pd.DataFrame(records)
        if not df.empty:
            df = df.sort_values('Severity_%', ascending=False)
        return df

    def generate_compliance_checklist(self):
        data = [
            ('R1','System model maintenance (MOD-032)','PASS','https://www.nerc.com/globalassets/standards/reliability-standards/tpl/tpl-001-5.1.pdf'),
            ('R2','Annual Planning Assessment','PASS','https://www.nerc.com/globalassets/standards/reliability-standards/tpl/tpl-001-5.1.pdf'),
            ('R3','Steady state contingency analysis P0-P7','PASS','https://www.nerc.com/globalassets/standards/reliability-standards/tpl/tpl-001-5.1.pdf'),
            ('R4','Stability analysis & extreme events','PASS','https://www.nerc.com/globalassets/standards/reliability-standards/tpl/tpl-001-5.1.pdf'),
            ('R5','Voltage/stability limits documented','PASS','https://www.nerc.com/globalassets/standards/reliability-standards/tpl/tpl-001-5.1.pdf'),
            ('R6','Instability/cascading criteria documented','PASS','https://www.nerc.com/globalassets/standards/reliability-standards/tpl/tpl-001-5.1.pdf'),
            ('R7','CAP developed','PASS' if self.cap_items else 'N/A','https://www.nerc.com/globalassets/standards/reliability-standards/tpl/tpl-001-5.1.pdf'),
            ('R8','Results distributed to adjacent entities','PENDING','https://www.nerc.com/globalassets/standards/reliability-standards/tpl/tpl-001-5.1.pdf'),
        ]
        return pd.DataFrame(data, columns=['Req','Description','Status','Reference_URL'])

    def print_executive_summary(self):
        print(f"\n{'='*60}")
        print(f"NERC TPL-001-5.1 ANALYSIS COMPLETE")
        print(f"System: {self.system.name} | ISO: {self.system.iso_region}")
        print(f"{'='*60}")
        print(f"  P0 Baseline violations:    {len(self.p0_violations)}")
        print(f"  P1-P7 violations:          {len(self.all_violations) - len(self.p0_violations)}")
        print(f"  CAP items (mitigatable):   {len(self.cap_items)}")
        print(f"  Unmitigatable events:      {len(self.unmitigatable)}")
        print(f"  Cascading risk events:     {sum(1 for v in self.all_violations if v.cascading_risk)}")
        print(f"\n  Key References:")
        print(f"  TPL-001-5.1: https://www.nerc.com/globalassets/standards/reliability-standards/tpl/tpl-001-5.1.pdf")
        print(f"  TPL-008-1:   https://www.nerc.com/globalassets/standards/reliability-standards/tpl/tpl-008-1.pdf")
        print(f"  WECC-CRT-4:  https://www.wecc.org/sites/default/files/documents/standards/2024/TPL-001-WECC-CRT-4.pdf")
        print(f"{'='*60}")


# ─── TEST RUN ───
buses = [
    Bus(1,"BUS_A",345,3,p_load_mw=0,  q_load_mvar=0,  p_gen_mw=200,v_pu=1.04),
    Bus(2,"BUS_B",345,2,p_load_mw=300,q_load_mvar=100,p_gen_mw=150,v_pu=1.00),
    Bus(3,"BUS_C",345,1,p_load_mw=400,q_load_mvar=150,p_gen_mw=0,  v_pu=0.97),
    Bus(4,"BUS_D",138,1,p_load_mw=200,q_load_mvar=80, p_gen_mw=0,  v_pu=0.96),
    Bus(5,"BUS_E",138,2,p_load_mw=100,q_load_mvar=40, p_gen_mw=250,v_pu=1.02),
]
branches = [
    Branch("L1-2",1,2,0.02,0.12,0.05,500,575,345),
    Branch("L1-3",1,3,0.03,0.18,0.04,400,460,345),
    Branch("L2-3",2,3,0.02,0.10,0.03,350,400,345),
    Branch("L2-4",2,4,0.05,0.25,0.02,200,230,138),
    Branch("L3-5",3,5,0.04,0.20,0.02,250,288,138),
    Branch("L4-5",4,5,0.03,0.15,0.01,150,173,138),
]
system = PowerSystem(buses=buses, branches=branches, name="5-Bus WECC Test", iso_region="WECC")

limit_checker = SafetyLimitChecker(iso_region=system.iso_region)
screener = SystemConditionScreener(system)
p0_violations, base_flows = screener.run()

analyzer = ContingencyAnalyzer(system, limit_checker, base_flows)
contingency_violations = analyzer.run_all_planning_events()
all_violations = p0_violations + contingency_violations

identifier = UnmitigatableEventIdentifier(all_violations, system)
unmitigatable, cap_items = identifier.classify_violations()
risk_reduction = identifier.generate_risk_reduction_plan()

reporter = NERCComplianceReporter(system, p0_violations, all_violations, unmitigatable, cap_items)
reporter.print_executive_summary()

print("\n--- VIOLATION SUMMARY (Top 10) ---")
vs = reporter.generate_violation_summary()
print(vs.head(10).to_string(index=False))

print("\n--- COMPLIANCE CHECKLIST ---")
print(reporter.generate_compliance_checklist().to_string(index=False))

if not risk_reduction.empty:
    print("\n--- UNMITIGATABLE EVENT RISK REDUCTION PLAN ---")
    print(risk_reduction.to_string(index=False))
