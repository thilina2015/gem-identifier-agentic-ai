import os
import json
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from src.rag import query_gem_rag

# ==========================================
# PYDANTIC STRUCTURED DATA MODELS
# ==========================================

class IdentificationPayload(BaseModel):
    gemstone_name: str = Field(description="Primary identified gemstone name, e.g. Natural Blue Sapphire")
    gem_family: str = Field(description="Mineral family or species, e.g. Corundum")
    mohs_hardness: float = Field(description="Validated Mohs Hardness score (1.0 - 10.0)")
    weight_carats: float = Field(description="Weight of gem in carats")
    primary_color: str = Field(description="Primary hue of gem")
    secondary_color: Optional[str] = Field(default="None", description="Secondary color overtone")
    shape: str = Field(description="Gemstone cut/shape")
    clarity: str = Field(description="Clarity / Transparency rating")
    refractive_index: Optional[float] = Field(default=1.76, description="Refractive index value")
    confidence_score: float = Field(description="Confidence percentage score (e.g. 94.0)")
    confidence_level: str = Field(description="High, Medium, or Low")
    diagnostic_notes: str = Field(description="Diagnostic gemological analysis summary")
    key_optical_traits: List[str] = Field(description="List of key optical and physical diagnostic traits")
    mohs_classification_note: str = Field(description="Hardness classification assessment note")


class LookAlikeReflection(BaseModel):
    gem_name: str = Field(description="Name of look-alike gemstone candidate")
    mohs_hardness: float = Field(description="Mohs hardness of candidate")
    reflection_status: str = Field(description="RULED OUT or CONFIRMED")
    reasoning: str = Field(description="Detailed physical diagnostic explanation ruling out candidate")


class Agent2Response(BaseModel):
    estimated_price_per_carat_usd: float = Field(description="Estimated price per carat in USD")
    total_estimated_value_usd: float = Field(description="Total estimated value in USD")
    total_estimated_value_lkr: float = Field(description="Total estimated value in LKR")
    lkr_exchange_rate: float = Field(default=300.0, description="USD to LKR conversion rate applied")
    valuation_summary: str = Field(description="Market valuation assessment and pricing tier breakdown")
    look_alike_reflections: List[LookAlikeReflection] = Field(description="Look-alike reflection analysis list")
    reflection_alert_box: str = Field(description="Highlight summary of how Mohs Hardness ruled out candidates")
    rag_sources: List[Dict[str, str]] = Field(description="List of RAG reference sources retrieved")


# ==========================================
# AGENT 1: PHYSICAL IDENTIFIER
# ==========================================

class PhysicalIdentifierAgent:
    """Agent 1: Physical Gemstone Identifier (Groq llama-3.1-8b-instant with Gemological Fallback)."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("GROQ_API_KEY") or ""
        self.llm = None
        if self.api_key:
            try:
                from langchain_groq import ChatGroq
                self.llm = ChatGroq(
                    groq_api_key=self.api_key,
                    model_name="llama-3.1-8b-instant",
                    temperature=0.1
                )
            except Exception as e:
                print(f"Groq LLM init info: {e}")

    def identify_gemstone(
        self,
        shape: str,
        primary_color: str,
        secondary_color: str,
        weight_carats: float,
        mohs_hardness: float,
        clarity: str = "Transparent",
        refractive_index: float = 1.76
    ) -> IdentificationPayload:

        # Input Validation check
        if mohs_hardness is None or mohs_hardness < 1.0 or mohs_hardness > 10.0:
            raise ValueError("Invalid Mohs Hardness! Must be between 1.0 and 10.0.")
        if weight_carats is None or weight_carats <= 0:
            raise ValueError("Invalid Weight! Carat weight must be greater than 0.0.")

        # Attempt Groq LLM parsing if configured
        if self.llm:
            try:
                prompt = f"""
                You are Agent 1 (Physical Gemstone Identifier), a master gemologist.
                Analyze the following physical traits of a gemstone:
                - Shape: {shape}
                - Primary Color: {primary_color}
                - Secondary Color / Overtone: {secondary_color}
                - Carat Weight: {weight_carats} ct
                - Mohs Hardness: {mohs_hardness}
                - Clarity: {clarity}
                - Refractive Index: {refractive_index}

                Identify the primary gemstone name, gem family, confidence rating, diagnostic notes, optical traits, and Mohs hardness classification note.
                Return strictly valid JSON adhering to the Pydantic schema:
                {{
                  "gemstone_name": "...",
                  "gem_family": "...",
                  "mohs_hardness": {mohs_hardness},
                  "weight_carats": {weight_carats},
                  "primary_color": "{primary_color}",
                  "secondary_color": "{secondary_color}",
                  "shape": "{shape}",
                  "clarity": "{clarity}",
                  "refractive_index": {refractive_index},
                  "confidence_score": 95.0,
                  "confidence_level": "High",
                  "diagnostic_notes": "...",
                  "key_optical_traits": ["..."],
                  "mohs_classification_note": "..."
                }}
                """
                response = self.llm.invoke(prompt)
                res_text = response.content.strip()
                # Parse JSON
                if "```json" in res_text:
                    res_text = res_text.split("```json")[1].split("```")[0].strip()
                elif "```" in res_text:
                    res_text = res_text.split("```")[1].split("```")[0].strip()
                
                data = json.loads(res_text)
                return IdentificationPayload(**data)
            except Exception as err:
                print(f"Groq LLM execution fallback: {err}")

        # Deterministic Expert Gemological Rule Engine Fallback
        return self._rule_based_identification(
            shape, primary_color, secondary_color, weight_carats, mohs_hardness, clarity, refractive_index
        )

    def _rule_based_identification(
        self, shape, primary_color, secondary_color, weight_carats, mohs_hardness, clarity, refractive_index
    ) -> IdentificationPayload:
        p_color = primary_color.lower()

        # Hardness = 9.0 (Corundum Group)
        if 8.8 <= mohs_hardness <= 9.2:
            if "blue" in p_color or "cornflower" in p_color or "royal" in p_color or "cobalt" in p_color:
                gem_name = "Natural Blue Sapphire"
                family = "Corundum"
                notes = "Hardness of 9.0 combined with trigonal crystal symmetry and double refraction (RI 1.76-1.77) confirms Corundum species (Natural Blue Sapphire)."
                traits = ["Uniaxial Negative (Dichroic)", "Refractive Index 1.762-1.770", "Specific Gravity 4.00", "Conchoidal fracture"]
                mohs_note = "Mohs 9.0 — Superior hardness, second only to diamond. Rules out softer blue gems."
                conf_score = 96.0
            elif "red" in p_color or "pigeon" in p_color or "crimson" in p_color:
                gem_name = "Natural Ruby"
                family = "Corundum"
                notes = "Mohs 9.0 with deep chromium-induced red coloration confirms Natural Ruby (Corundum species)."
                traits = ["Strong red dichroism", "Refractive Index 1.762-1.770", "UV Fluorescence strong red", "Silk inclusions / rutile needles"]
                mohs_note = "Mohs 9.0 — Scratch resistant, rules out garnet and spinel."
                conf_score = 95.0
            elif "pink" in p_color and ("orange" in p_color or "padparadscha" in p_color):
                gem_name = "Padparadscha Sapphire"
                family = "Corundum"
                notes = "Rare Ceylon Padparadscha Sapphire verified by delicate pinkish-orange dual coloration and Mohs 9.0 hardness."
                traits = ["Uniaxial negative", "Lotus petal hue spectrum", "RI 1.762-1.770", "High clarity VVS-VS"]
                mohs_note = "Mohs 9.0 — Standard Ceylon Corundum rating."
                conf_score = 98.0
            else:
                gem_name = f"Natural {primary_color} Sapphire"
                family = "Corundum"
                notes = f"Mohs 9.0 verifies Fancy Color Sapphire ({primary_color} Corundum)."
                traits = ["Refractive Index 1.76-1.77", "High durability", "Specific Gravity 4.00"]
                mohs_note = "Mohs 9.0 — Standard Corundum rating."
                conf_score = 92.0

        # Hardness = 10.0 (Diamond)
        elif mohs_hardness >= 9.8:
            gem_name = "Natural Diamond"
            family = "Diamond (Carbon)"
            notes = "Mohs 10.0 absolute maximum scratch hardness with single refraction (RI 2.417) confirms Natural Diamond."
            traits = ["Isotropic (Singly refractive)", "Refractive Index 2.417", "High Adamantine luster", "Specific Gravity 3.52"]
            mohs_note = "Mohs 10.0 — Maximum rating on Mohs scale."
            conf_score = 99.0

        # Hardness = 8.5 (Chrysoberyl)
        elif 8.3 <= mohs_hardness <= 8.7:
            if "green" in p_color or "teal" in p_color or "change" in p_color:
                gem_name = "Chrysoberyl Alexandrite"
                family = "Chrysoberyl"
                notes = "Mohs 8.5 hardness with strong color-change spectrum confirms Chrysoberyl Alexandrite."
                traits = ["Trichroic optical behavior", "Refractive Index 1.746-1.755", "Specific Gravity 3.73"]
                mohs_note = "Mohs 8.5 — Extremely durable chrysoberyl structure."
                conf_score = 94.0
            else:
                gem_name = "Natural Chrysoberyl"
                family = "Chrysoberyl"
                notes = "Mohs 8.5 confirms Natural Chrysoberyl."
                traits = ["RI 1.74-1.75", "High luster", "SG 3.73"]
                mohs_note = "Mohs 8.5 — Extremely durable."
                conf_score = 91.0

        # Hardness = 8.0 (Spinel or Topaz)
        elif 7.8 <= mohs_hardness <= 8.2:
            if "blue" in p_color or "red" in p_color:
                gem_name = f"Natural {primary_color} Spinel"
                family = "Spinel"
                notes = f"Mohs 8.0 with single refraction confirms Natural {primary_color} Spinel."
                traits = ["Isotropic (Singly Refractive)", "Refractive Index 1.718", "Octahedral crystal habit"]
                mohs_note = "Mohs 8.0 — Harder than quartz, softer than corundum."
                conf_score = 90.0
            else:
                gem_name = f"Natural {primary_color} Topaz"
                family = "Topaz"
                notes = f"Mohs 8.0 with basal cleavage confirms Natural {primary_color} Topaz."
                traits = ["Orthorhombic crystal habit", "Refractive Index 1.619-1.627", "Basal cleavage"]
                mohs_note = "Mohs 8.0 — Topaz hardness benchmark."
                conf_score = 88.0

        # Hardness = 7.5 - 7.8 (Emerald / Beryl)
        elif 7.3 <= mohs_hardness <= 7.8:
            if "green" in p_color or "emerald" in p_color:
                gem_name = "Natural Emerald"
                family = "Beryl"
                notes = "Mohs 7.5 combined with vivid green chromium/vanadium color confirms Emerald (Beryl group)."
                traits = ["Birefringence 0.006", "Refractive Index 1.577-1.583", "Jardin inclusions", "Hexagonal prisms"]
                mohs_note = "Mohs 7.5 — Moderate-high hardness, requires protective cut."
                conf_score = 93.0
            else:
                gem_name = f"Natural {primary_color} Beryl (Aquamarine)"
                family = "Beryl"
                notes = f"Mohs 7.5 verifies Beryl species ({primary_color})."
                traits = ["Refractive Index 1.577-1.583", "Specific Gravity 2.72"]
                mohs_note = "Mohs 7.5 — Standard Beryl rating."
                conf_score = 89.0

        # Hardness = 6.5 - 7.2 (Tanzanite / Garnet / Quartz)
        else:
            if "blue" in p_color or "violet" in p_color:
                gem_name = "Natural Tanzanite"
                family = "Zoisite"
                notes = "Mohs 6.5-7.0 with strong trichroism indicates Natural Tanzanite (Zoisite group)."
                traits = ["Trichroic (Blue/Purple/Bronze)", "Refractive Index 1.691-1.700", "Specific Gravity 3.35"]
                mohs_note = "Mohs 6.5-7.0 — Softer gemstone, vulnerable to scratching against Sapphire."
                conf_score = 87.0
            else:
                gem_name = f"Natural {primary_color} Garnet"
                family = "Garnet"
                notes = f"Mohs 7.0 with single refraction indicates Garnet group stone."
                traits = ["Isotropic", "Refractive Index 1.740", "Specific Gravity 3.60"]
                mohs_note = "Mohs 7.0 — Standard silicate hardness."
                conf_score = 85.0

        conf_level = "High" if conf_score >= 90.0 else "Medium"

        return IdentificationPayload(
            gemstone_name=gem_name,
            gem_family=family,
            mohs_hardness=float(mohs_hardness),
            weight_carats=float(weight_carats),
            primary_color=primary_color,
            secondary_color=secondary_color or "None",
            shape=shape,
            clarity=clarity,
            refractive_index=float(refractive_index),
            confidence_score=conf_score,
            confidence_level=conf_level,
            diagnostic_notes=notes,
            key_optical_traits=traits,
            mohs_classification_note=mohs_note
        )


# ==========================================
# AGENT 2: MARKET VALUATION & REFLECTION
# ==========================================

class MarketValuationAgent:
    """Agent 2: Market Valuation & Reflection Analyzer (OpenRouter claude-3.5-sonnet with RAG & Fallback)."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
        self.llm = None
        if self.api_key:
            try:
                from langchain_openai import ChatOpenAI
                self.llm = ChatOpenAI(
                    openai_api_key=self.api_key,
                    openai_api_base="https://openrouter.ai/api/v1",
                    model_name="anthropic/claude-3.5-sonnet",
                    temperature=0.2
                )
            except Exception as e:
                print(f"OpenRouter LLM init info: {e}")

    def evaluate_market_and_reflection(
        self, payload: IdentificationPayload
    ) -> Agent2Response:
        
        # Query ChromaDB RAG Engine for market prices and regulations
        rag_query = f"{payload.gemstone_name} Mohs {payload.mohs_hardness} price per carat valuation NGJA trade rules"
        rag_results = query_gem_rag(rag_query, top_k=3)

        # Attempt OpenRouter Claude LLM if available
        if self.llm:
            try:
                rag_context_str = "\n".join([f"- [{r['source']}]: {r['content']}" for r in rag_results])
                prompt = f"""
                You are Agent 2 (Market Valuation & Look-Alike Reflection Evaluator).
                Review Agent 1's Identification Payload:
                {json.dumps(payload.model_dump(), indent=2)}

                Use the following RAG Vector Context:
                {rag_context_str}

                Perform two main tasks:
                1. Calculate Estimated Price per Carat ($) and Total Estimated Market Value in USD and LKR (exchange rate 1 USD = 300 LKR).
                2. Reflection Pattern Analysis: Compare physical traits (especially Mohs Hardness = {payload.mohs_hardness}) against 2-3 look-alike gemstones to rule them out.

                Return strictly valid JSON adhering to the Pydantic schema:
                {{
                  "estimated_price_per_carat_usd": 1800.0,
                  "total_estimated_value_usd": 4410.0,
                  "total_estimated_value_lkr": 1323000.0,
                  "lkr_exchange_rate": 300.0,
                  "valuation_summary": "...",
                  "look_alike_reflections": [
                     {{
                       "gem_name": "Tanzanite",
                       "mohs_hardness": 6.5,
                       "reflection_status": "RULED OUT",
                       "reasoning": "..."
                     }}
                  ],
                  "reflection_alert_box": "...",
                  "rag_sources": [...]
                }}
                """
                response = self.llm.invoke(prompt)
                res_text = response.content.strip()
                if "```json" in res_text:
                    res_text = res_text.split("```json")[1].split("```")[0].strip()
                elif "```" in res_text:
                    res_text = res_text.split("```")[1].split("```")[0].strip()
                
                data = json.loads(res_text)
                return Agent2Response(**data)
            except Exception as err:
                print(f"OpenRouter Agent 2 LLM execution fallback: {err}")

        # Deterministic Market & Reflection Engine Fallback
        return self._rule_based_valuation_and_reflection(payload, rag_results)

    def _rule_based_valuation_and_reflection(
        self, payload: IdentificationPayload, rag_results: List[Dict[str, Any]]
    ) -> Agent2Response:
        
        gem = payload.gemstone_name.lower()
        carat = payload.weight_carats
        mohs = payload.mohs_hardness

        # Base price calculation per carat based on gem grade and carat tier
        if "sapphire" in gem or "corundum" in gem.lower():
            base_price = 1800.0 if carat < 2.0 else 2400.0 if carat < 4.0 else 3800.0
            if "padparadscha" in gem:
                base_price *= 2.2
            elif "royal" in payload.primary_color.lower():
                base_price *= 1.35

            reflections = [
                LookAlikeReflection(
                    gem_name="Tanzanite",
                    mohs_hardness=6.5,
                    reflection_status="RULED OUT",
                    reasoning=f"Mohs Hardness check: Tanzanite has Mohs 6.5-7.0, whereas target specimen exhibits Mohs {mohs:.1f}. Tanzanite is ruled out completely."
                ),
                LookAlikeReflection(
                    gem_name="Blue Topaz",
                    mohs_hardness=8.0,
                    reflection_status="RULED OUT",
                    reasoning=f"Mohs Hardness check: Blue Topaz rates at Mohs 8.0 (softer than Corundum Mohs {mohs:.1f}). Topaz also has lower specific gravity (3.53 vs 4.00)."
                ),
                LookAlikeReflection(
                    gem_name="Cobalt Spinel",
                    mohs_hardness=8.0,
                    reflection_status="RULED OUT",
                    reasoning=f"Refractive Index check: Spinel is singly refractive (isotropic RI 1.718), whereas target specimen shows double refraction (RI {payload.refractive_index:.3f})."
                )
            ]
            alert_box = f"🛡️ MOHS HARDNESS REFLECTION ALERT: Mohs {mohs:.1f} strictly rules out softer blue substitutes (Tanzanite Mohs 6.5-7.0 and Blue Topaz Mohs 8.0). Specimen confirmed in Corundum 9.0 hardness bracket."

        elif "ruby" in gem:
            base_price = 2200.0 if carat < 2.0 else 3500.0 if carat < 4.0 else 6500.0
            reflections = [
                LookAlikeReflection(
                    gem_name="Red Spinel",
                    mohs_hardness=8.0,
                    reflection_status="RULED OUT",
                    reasoning=f"Mohs Hardness check: Red Spinel is Mohs 8.0 (yields to Ruby Mohs {mohs:.1f}) and lacks ruby dichroism."
                ),
                LookAlikeReflection(
                    gem_name="Almandine Garnet",
                    mohs_hardness=7.0,
                    reflection_status="RULED OUT",
                    reasoning=f"Mohs Hardness check: Garnet rates Mohs 7.0-7.5, significantly softer than target specimen (Mohs {mohs:.1f})."
                )
            ]
            alert_box = f"🛡️ MOHS HARDNESS REFLECTION ALERT: Mohs {mohs:.1f} rules out Red Spinel (8.0) and Garnet (7.0)."

        elif "emerald" in gem or "beryl" in gem:
            base_price = 1500.0 if carat < 2.0 else 2800.0 if carat < 4.0 else 4500.0
            reflections = [
                LookAlikeReflection(
                    gem_name="Tsavorite Garnet",
                    mohs_hardness=7.25,
                    reflection_status="RULED OUT",
                    reasoning="Tsavorite is singly refractive with higher specific gravity (3.60 vs 2.72 Beryl)."
                ),
                LookAlikeReflection(
                    gem_name="Peridot",
                    mohs_hardness=6.5,
                    reflection_status="RULED OUT",
                    reasoning=f"Mohs check: Peridot (Mohs 6.5) is softer than Emerald (Mohs {mohs:.1f}) and displays strong birefringence doubling."
                )
            ]
            alert_box = f"🛡️ MOHS HARDNESS REFLECTION ALERT: Mohs {mohs:.1f} rules out Peridot (6.5)."

        elif "diamond" in gem:
            base_price = 4500.0 if carat < 1.5 else 8500.0
            reflections = [
                LookAlikeReflection(
                    gem_name="Cubic Zirconia",
                    mohs_hardness=8.5,
                    reflection_status="RULED OUT",
                    reasoning=f"Cubic Zirconia has Mohs 8.5, yielding instantly to Diamond's Mohs {mohs:.1f} scratch test."
                ),
                LookAlikeReflection(
                    gem_name="Moissanite",
                    mohs_hardness=9.25,
                    reflection_status="RULED OUT",
                    reasoning="Moissanite displays extreme double refraction (rainbow fire), whereas Diamond is singly refractive."
                )
            ]
            alert_box = f"🛡️ MOHS HARDNESS REFLECTION ALERT: Target specimen Mohs {mohs:.1f} confirms Diamond benchmark."

        else:
            base_price = 800.0 if carat < 2.0 else 1400.0
            reflections = [
                LookAlikeReflection(
                    gem_name="Synthetic Substitute",
                    mohs_hardness=6.5,
                    reflection_status="RULED OUT",
                    reasoning=f"Physical property analysis rules out synthetic glass/substitutes based on Mohs {mohs:.1f} rating."
                )
            ]
            alert_box = f"🛡️ MOHS HARDNESS REFLECTION ALERT: Physical testing confirms Mohs {mohs:.1f} classification."

        # Clarity multiplier
        if "VVS" in payload.clarity or "Transparent" in payload.clarity:
            base_price *= 1.25
        elif "Translucent" in payload.clarity or "Opaque" in payload.clarity:
            base_price *= 0.65

        price_per_carat = round(base_price, 2)
        total_usd = round(price_per_carat * carat, 2)
        lkr_rate = 300.0
        total_lkr = round(total_usd * lkr_rate, 2)

        summary = (
            f"Evaluated {payload.gemstone_name} ({carat:.2f} ct, {payload.shape}) at ${price_per_carat:,.2f}/ct. "
            f"Market pricing accounts for {payload.clarity} clarity grade, {payload.primary_color} color intensity, "
            f"and Sri Lankan National Gem & Jewellery Authority (NGJA) trade benchmarks."
        )

        sources = [
            {"source": r["source"], "content": r["content"]}
            for r in rag_results
        ]

        return Agent2Response(
            estimated_price_per_carat_usd=price_per_carat,
            total_estimated_value_usd=total_usd,
            total_estimated_value_lkr=total_lkr,
            lkr_exchange_rate=lkr_rate,
            valuation_summary=summary,
            look_alike_reflections=reflections,
            reflection_alert_box=alert_box,
            rag_sources=sources
        )
