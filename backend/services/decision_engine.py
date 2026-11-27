"""
TransitPulse AI - Intelligent Decision Engine
Generates transparent, auditable, and actionable tactical recommendations based on
real-time telemetry, multi-horizon ML forecasts, and what-if simulation states.

Core Human-in-the-Loop Principle:
All generated advisories are strictly advisory. Execution requires manual review
and explicit authorization by an authorized control-room operator or administrator.
"""

from datetime import datetime, timezone
from typing import Dict, Any, List, Optional
import uuid


class OperationalAdvisory:
    """Represents a discrete tactical recommendation with full rationale."""

    def __init__(
        self,
        station_id: str,
        category: str,
        priority: str,
        title: str,
        action: str,
        rationale: str,
        expected_impact: str,
        advisory_id: Optional[str] = None,
        status: str = "PENDING_APPROVAL",
        requires_human_approval: bool = True,
        wait_reduction_min: float = 0.0,
        resource_cost_units: float = 1.0,
        objective_score: float = 0.0,
        pareto_optimal: bool = True,
    ):
        self.advisory_id = advisory_id or f"ADV-{datetime.now(timezone.utc).year}-{uuid.uuid4().hex[:6].upper()}"
        self.station_id = station_id
        self.category = category  # HEADWAY_ADJUSTMENT, GATE_CONTROL, STAFF_DISPATCH, PASSENGER_DIVERSION, INGRESS_RESTRICTION, PLATFORM_BALANCING
        self.priority = priority  # CRITICAL, HIGH, MEDIUM, INFO
        self.title = title
        self.action = action
        self.rationale = rationale
        self.expected_impact = expected_impact
        self.status = status  # PENDING_APPROVAL, APPROVED, REJECTED, EXECUTED
        self.requires_human_approval = requires_human_approval
        self.wait_reduction_min = round(float(wait_reduction_min), 2)
        self.resource_cost_units = round(float(resource_cost_units), 2)
        self.objective_score = round(float(objective_score), 3)
        self.pareto_optimal = bool(pareto_optimal)
        self.created_at = datetime.now(timezone.utc).isoformat()
        self.reviewed_by = None
        self.reviewed_at = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "advisory_id": self.advisory_id,
            "station_id": self.station_id,
            "category": self.category,
            "priority": self.priority,
            "title": self.title,
            "action": self.action,
            "rationale": self.rationale,
            "expected_impact": self.expected_impact,
            "status": self.status,
            "requires_human_approval": self.requires_human_approval,
            "wait_reduction_min": self.wait_reduction_min,
            "resource_cost_units": self.resource_cost_units,
            "objective_score": self.objective_score,
            "pareto_optimal": self.pareto_optimal,
            "created_at": self.created_at,
            "reviewed_by": self.reviewed_by,
            "reviewed_at": self.reviewed_at
        }


class IntelligentDecisionEngine:
    """
    Expert rule-driven tactical advisory system.
    Evaluates current and projected metrics to propose mitigation playbooks.
    """

    def __init__(self):
        self._advisories_registry: Dict[str, OperationalAdvisory] = {}

    def generate_advisories(
        self,
        station_data: Dict[str, Any],
        forecast_data: Optional[Dict[str, Any]] = None,
        scenario_context: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Synthesizes telemetry, forecast horizons, and simulation conditions to produce advisories.
        """
        sid = station_data.get("station_id", "STN_NETWORK")
        name = station_data.get("name", sid)
        occ = station_data.get("current_occupancy_pct") or 0.0
        pax = station_data.get("current_passengers") or 0
        cap = station_data.get("capacity") or 1000
        entries = station_data.get("entries_per_min") or 0
        exits = station_data.get("exits_per_min") or 0

        # Extract horizon forecasts if available
        pax_30m = None
        occ_30m = None
        if forecast_data and "forecasts" in forecast_data:
            fcs = forecast_data["forecasts"]
            if "30" in fcs:
                pax_30m = fcs["30"].get("predicted_passenger_count")
                occ_30m = fcs["30"].get("predicted_occupancy_pct")
            elif isinstance(fcs, dict) and len(fcs) > 0:
                first_k = list(fcs.keys())[0]
                pax_30m = fcs[first_k].get("predicted_passenger_count")
                occ_30m = fcs[first_k].get("predicted_occupancy_pct")

        advisories: List[OperationalAdvisory] = []

        # Rule 1: Critical Overcrowding / Ingress Restriction
        if occ >= 85.0 or (occ_30m and occ_30m >= 85.0):
            reason = (
                f"Station '{name}' current occupancy is {occ:.1f}% "
                + (f"and projected to reach {occ_30m:.1f}% within 30 min. " if occ_30m else "")
                + f"Platform concourse density exceeds safety envelope (capacity {cap:,} pax)."
            )
            advisories.append(OperationalAdvisory(
                station_id=sid,
                category="INGRESS_RESTRICTION",
                priority="CRITICAL",
                title="Activate Pulse-Metering at Concourse Turnstiles",
                action="Limit turnstile throughput to 25 pax/min and temporarily pause entry escalators.",
                rationale=reason,
                expected_impact="Stabilizes concourse density within 4-6 minutes; prevents platform edge crowding."
            ))

        # Rule 2: Train Headway Compression / Service Injection
        inflow_deficit = (entries > exits * 1.3) or (occ >= 75.0) or (occ_30m and occ_30m >= 75.0)
        scenario_delay = scenario_context and scenario_context.get("type") in ["train_delay", "festival"]
        if inflow_deficit or scenario_delay:
            reason = (
                f"Inbound arrival rate ({entries} pax/min) exceeds station departure clearance. "
                + (f"Active scenario [{scenario_context.get('type')}] compounds platform dwell." if scenario_delay else "")
            )
            advisories.append(OperationalAdvisory(
                station_id=sid,
                category="HEADWAY_ADJUSTMENT",
                priority="HIGH",
                title="Compress Train Headway & Inject Standby Service",
                action="Request central transit dispatch to decrease train headway from 5.0m to 3.2m on monitored line.",
                rationale=reason,
                expected_impact="Boosts platform clearance rate by ~40%; absorbs commuter surge within 2 train cycles."
            ))

        # Rule 3: Station Personnel & Crowd Marshals Deployment
        if occ >= 70.0 or entries >= 90:
            advisories.append(OperationalAdvisory(
                station_id=sid,
                category="STAFF_DISPATCH",
                priority="HIGH",
                title="Deploy Platform & Stairwell Crowd Marshals",
                action=f"Dispatch 4 certified station crowd marshals to {name} Platform 1 & 2 stairwell landings.",
                rationale=f"Elevated passenger flow ({entries} entries/min) creates localized stairwell friction and slows disembarkation.",
                expected_impact="Maintains orderly boarding flow and reduces train dwell time by 15-20 seconds per stop."
            ))

        # Rule 4: Gate Reversibility & Egress Clearing
        if exits >= 60 and exits > entries:
            advisories.append(OperationalAdvisory(
                station_id=sid,
                category="GATE_CONTROL",
                priority="MEDIUM",
                title="Reconfigure Turnstiles to Outbound Egress Mode",
                action="Switch reversible turnstile gates 3-5 to exit-only mode and unlock wide accessible gate.",
                rationale=f"Disembarking train surge is generating exit gate backlog ({exits} exits/min).",
                expected_impact="Eliminates concourse exit bottleneck; prevents platform stairwell spillback."
            ))

        # Rule 5: Passenger Diversion & Advisory Messaging
        scenario_closure = scenario_context and scenario_context.get("type") in ["station_closure", "reduced_capacity"]
        if occ >= 90.0 or scenario_closure:
            advisories.append(OperationalAdvisory(
                station_id=sid,
                category="PASSENGER_DIVERSION",
                priority="CRITICAL" if scenario_closure else "HIGH",
                title="Broadcast Alternative Station Rerouting Advisory",
                action=f"Trigger mobile commuter notification and station P.A. advising transfer to adjacent network nodes.",
                rationale=(
                    f"Station {name} is at critical operational saturation ({occ:.1f}%)."
                    if not scenario_closure else
                    f"Operational restriction active: [{scenario_context.get('type')}]."
                ),
                expected_impact="Diverts an estimated 25-35% of non-essential commuter traffic to alternative routes."
            ))

        # Rule 6: Standard Operating Condition
        if not advisories:
            advisories.append(OperationalAdvisory(
                station_id=sid,
                category="MONITORING",
                priority="INFO",
                title="Maintain Baseline Surveillance Schedule",
                action="Continue automated telemetry polling; platform patrols nominal.",
                rationale=f"Station '{name}' operating smoothly at {occ:.1f}% capacity with stable flow rates.",
                expected_impact="Normal scheduled timetable maintained with zero intervention overhead.",
                requires_human_approval=False
            ))

        # Constrained Intervention Optimizer:
        # Objective J = 0.55 * (wait_reduction_norm) + 0.35 * (risk_severity_weight) - 0.10 * (resource_cost_norm)
        priority_weights = {"CRITICAL": 1.0, "HIGH": 0.78, "MEDIUM": 0.52, "INFO": 0.15}
        impact_profiles = {
            "INGRESS_RESTRICTION": (4.8, 2.0),
            "HEADWAY_ADJUSTMENT": (6.2, 4.5),
            "STAFF_DISPATCH": (2.4, 2.5),
            "GATE_CONTROL": (3.1, 1.0),
            "PASSENGER_DIVERSION": (4.0, 1.5),
            "MONITORING": (0.0, 0.2),
        }
        occ_factor = min(1.4, max(0.5, occ / 75.0))
        for adv in advisories:
            base_wait_red, cost_u = impact_profiles.get(adv.category, (2.0, 2.0))
            adv.wait_reduction_min = round(base_wait_red * occ_factor, 2)
            adv.resource_cost_units = round(cost_u, 2)
            p_w = priority_weights.get(adv.priority, 0.5)
            adv.objective_score = round(
                0.55 * min(1.0, adv.wait_reduction_min / 8.0) + 0.35 * p_w - 0.10 * (cost_u / 5.0),
                3
            )
            adv.pareto_optimal = (adv.wait_reduction_min / max(0.5, cost_u)) >= 1.0

        advisories.sort(key=lambda a: a.objective_score, reverse=True)

        # Register in memory store
        for adv in advisories:
            self._advisories_registry[adv.advisory_id] = adv

        return [adv.to_dict() for adv in advisories]

    def get_advisories(self, station_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Returns all registered advisories, optionally filtered by station."""
        results = list(self._advisories_registry.values())
        if station_id:
            results = [a for a in results if a.station_id == station_id]
        return [a.to_dict() for a in sorted(results, key=lambda x: x.created_at, reverse=True)]

    def approve_advisory(self, advisory_id: str, operator_username: str = "operator") -> Optional[Dict[str, Any]]:
        """Operator explicitly approves tactical advisory."""
        if advisory_id in self._advisories_registry:
            adv = self._advisories_registry[advisory_id]
            adv.status = "APPROVED"
            adv.reviewed_by = operator_username
            adv.reviewed_at = datetime.now(timezone.utc).isoformat()
            return adv.to_dict()
        return None

    def reject_advisory(self, advisory_id: str, operator_username: str = "operator") -> Optional[Dict[str, Any]]:
        """Operator rejects tactical advisory."""
        if advisory_id in self._advisories_registry:
            adv = self._advisories_registry[advisory_id]
            adv.status = "REJECTED"
            adv.reviewed_by = operator_username
            adv.reviewed_at = datetime.now(timezone.utc).isoformat()
            return adv.to_dict()
        return None


# Global singleton instance
decision_engine = IntelligentDecisionEngine()
