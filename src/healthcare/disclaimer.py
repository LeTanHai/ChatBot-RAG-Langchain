"""
Medical disclaimer manager for compliance and safety.
CRITICAL: All healthcare responses must include appropriate disclaimers.
"""
from typing import Dict, Any
from dataclasses import dataclass


@dataclass
class DisclaimerConfig:
    """Configuration for medical disclaimers."""
    include_always: bool = True
    emergency_number: str = "911"
    show_emergency_info: bool = True


class MedicalDisclaimerManager:
    """
    Manages medical disclaimers and compliance messaging.
    Ensures all responses meet legal and ethical standards.
    """
    
    STANDARD_DISCLAIMER = """
⚠️ **IMPORTANT MEDICAL DISCLAIMER**

This AI assistant provides general health information only and is NOT a substitute 
for professional medical advice, diagnosis, or treatment. Always seek the advice 
of your physician or other qualified health provider with any questions you may 
have regarding a medical condition.

Never disregard professional medical advice or delay seeking it because of 
something you have read here.
"""
    
    EMERGENCY_DISCLAIMER = """
🚨 **EMERGENCY ALERT**

If you are experiencing a medical emergency, call 911 (US) or your local 
emergency number immediately. Do not rely on this AI assistant for emergency care.

**Emergency Warning Signs:**
- Chest pain or pressure
- Difficulty breathing
- Severe bleeding
- Loss of consciousness
- Sudden confusion or difficulty speaking
- Severe allergic reactions
"""
    
    MEDICATION_DISCLAIMER = """
💊 **MEDICATION INFORMATION NOTICE**

The medication information provided is for educational purposes only. Do not 
start, stop, or change any medication without consulting your healthcare provider. 
Always follow your doctor's instructions and read the medication label carefully.
"""
    
    def __init__(self, config: DisclaimerConfig = None):
        """Initialize disclaimer manager."""
        self.config = config or DisclaimerConfig()
    
    def get_standard_disclaimer(self) -> str:
        """Get the standard medical disclaimer."""
        return self.STANDARD_DISCLAIMER.strip()
    
    def get_emergency_disclaimer(self) -> str:
        """Get the emergency situation disclaimer."""
        return self.EMERGENCY_DISCLAIMER.strip()
    
    def get_medication_disclaimer(self) -> str:
        """Get the medication-specific disclaimer."""
        return self.MEDICATION_DISCLAIMER.strip()
    
    def add_disclaimer_to_response(
        self,
        response: str,
        urgency_level: str = "low",
        includes_medication: bool = False
    ) -> str:
        """
        Add appropriate disclaimer to response.
        
        Args:
            response: The original response text
            urgency_level: "low", "medium", "high", or "emergency"
            includes_medication: Whether response includes medication info
            
        Returns:
            Response with disclaimer appended
        """
        disclaimers = []
        
        # Add emergency disclaimer for high urgency
        if urgency_level in ["high", "emergency"]:
            disclaimers.append(self.get_emergency_disclaimer())
        
        # Add medication disclaimer if needed
        if includes_medication:
            disclaimers.append(self.get_medication_disclaimer())
        
        # Always add standard disclaimer (unless disabled)
        if self.config.include_always:
            disclaimers.append(self.get_standard_disclaimer())
        
        # Combine response with disclaimers
        if disclaimers:
            disclaimer_text = "\n\n---\n\n".join(disclaimers)
            return f"{response}\n\n---\n\n{disclaimer_text}"
        
        return response
    
    def get_emergency_contact_info(self) -> Dict[str, Any]:
        """
        Get emergency contact information.
        
        Returns:
            Dictionary with emergency contact details
        """
        return {
            "us_emergency": "911",
            "poison_control": "1-800-222-1222",
            "suicide_prevention": "988",
            "crisis_text": "Text HOME to 741741",
            "message": "For immediate emergency assistance, call 911"
        }
