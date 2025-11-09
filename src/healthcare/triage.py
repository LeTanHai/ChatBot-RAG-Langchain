"""
Medical triage system for emergency detection and urgency assessment.
CRITICAL: Identifies emergency situations and routes to immediate care.
"""
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
import re


@dataclass
class TriageResult:
    """Result of triage assessment."""
    urgency_level: str  # "low", "medium", "high", "emergency"
    red_flags: List[str]  # Emergency indicators found
    recommendation: str  # What user should do
    requires_immediate_care: bool  # Whether to show emergency alert


class MedicalTriageSystem:
    """
    Triage system for assessing urgency of medical queries.
    Implements red flag detection for emergency situations.
    """
    
    # Emergency red flags - require immediate medical attention
    EMERGENCY_RED_FLAGS = {
        "cardiac": [
            "chest pain", "chest pressure", "heart attack",
            "severe chest pain", "crushing chest pain"
        ],
        "respiratory": [
            "can't breathe", "cannot breathe", "difficulty breathing",
            "shortness of breath", "severe shortness", "choking"
        ],
        "neurological": [
            "stroke", "sudden weakness", "face drooping",
            "slurred speech", "severe headache", "worst headache",
            "sudden confusion", "loss of consciousness", "unconscious",
            "seizure", "convulsion"
        ],
        "bleeding": [
            "severe bleeding", "heavy bleeding", "bleeding won't stop",
            "coughing blood", "vomiting blood", "blood in stool"
        ],
        "trauma": [
            "severe injury", "broken bone", "head injury",
            "severe burn", "poisoning", "overdose"
        ],
        "allergic": [
            "anaphylaxis", "severe allergic reaction",
            "throat swelling", "tongue swelling", "face swelling"
        ],
        "mental_health": [
            "suicidal", "want to die", "kill myself",
            "harm myself", "end my life"
        ]
    }
    
    # High urgency indicators - seek medical care soon
    HIGH_URGENCY_INDICATORS = [
        "severe pain", "high fever", "persistent vomiting",
        "severe diarrhea", "dehydration", "severe abdominal pain",
        "difficulty urinating", "blood in urine",
        "rapid heartbeat", "irregular heartbeat"
    ]
    
    # Medium urgency indicators - monitor and consult if worsens
    MEDIUM_URGENCY_INDICATORS = [
        "fever", "persistent cough", "pain", "swelling",
        "rash", "nausea", "dizziness", "fatigue"
    ]
    
    def __init__(self):
        """Initialize triage system."""
        pass
    
    def assess_urgency(self, query: str, context: Dict[str, Any] = None) -> TriageResult:
        """
        Assess urgency level of a medical query.
        
        Args:
            query: User's medical query or symptoms
            context: Optional additional context (symptoms list, duration, etc.)
            
        Returns:
            TriageResult with urgency assessment
        """
        query_lower = query.lower()
        detected_red_flags = []
        urgency_level = "low"
        requires_immediate_care = False
        
        # 1. Check for emergency red flags
        for category, flags in self.EMERGENCY_RED_FLAGS.items():
            for flag in flags:
                if flag in query_lower:
                    detected_red_flags.append(f"{category}: {flag}")
                    urgency_level = "emergency"
                    requires_immediate_care = True
        
        # 2. Check for high urgency if no emergency found
        if urgency_level != "emergency":
            for indicator in self.HIGH_URGENCY_INDICATORS:
                if indicator in query_lower:
                    urgency_level = "high"
                    break
        
        # 3. Check for medium urgency if still low
        if urgency_level == "low":
            for indicator in self.MEDIUM_URGENCY_INDICATORS:
                if indicator in query_lower:
                    urgency_level = "medium"
                    break
        
        # Generate recommendation
        recommendation = self._generate_recommendation(
            urgency_level,
            detected_red_flags,
            context
        )
        
        return TriageResult(
            urgency_level=urgency_level,
            red_flags=detected_red_flags,
            recommendation=recommendation,
            requires_immediate_care=requires_immediate_care
        )
    
    def _generate_recommendation(
        self,
        urgency_level: str,
        red_flags: List[str],
        context: Dict[str, Any] = None
    ) -> str:
        """Generate appropriate recommendation based on urgency."""
        
        if urgency_level == "emergency":
            return """🚨 **CALL 911 IMMEDIATELY**

Your symptoms may indicate a serious medical emergency. 
Do not wait - call 911 or go to the nearest emergency room now."""
        
        elif urgency_level == "high":
            return """⚠️ **SEEK MEDICAL CARE SOON**

Your symptoms suggest you should see a healthcare provider within the next 24 hours.
Consider visiting:
- Your primary care doctor
- An urgent care clinic
- Emergency room if symptoms worsen"""
        
        elif urgency_level == "medium":
            return """💡 **MONITOR AND CONSULT IF NEEDED**

Your symptoms should be monitored. Consider seeing a healthcare provider if:
- Symptoms persist for more than a few days
- Symptoms worsen
- New symptoms develop
- You have concerns about your condition"""
        
        else:  # low
            return """✅ **GENERAL GUIDANCE**

For minor symptoms, home care may be sufficient. However, consult a healthcare 
provider if you have concerns or if symptoms change."""
    
    def check_mental_health_crisis(self, query: str) -> bool:
        """
        Check if query indicates mental health crisis.
        
        Returns:
            True if crisis indicators detected
        """
        query_lower = query.lower()
        crisis_keywords = self.EMERGENCY_RED_FLAGS["mental_health"]
        
        return any(keyword in query_lower for keyword in crisis_keywords)
    
    def get_crisis_resources(self) -> Dict[str, str]:
        """Get mental health crisis resources."""
        return {
            "suicide_prevention": "988 (National Suicide Prevention Lifeline)",
            "crisis_text": "Text HOME to 741741 (Crisis Text Line)",
            "emergency": "911 for immediate danger",
            "message": "You are not alone. Help is available 24/7."
        }
