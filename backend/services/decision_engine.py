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
        requires_human_approval: bool = True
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
