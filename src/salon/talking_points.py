"""Talking points for the receptionist: treatment benefit, product role and persona angle.

We use fixed templates, so the salon manager can check every sentence.
"""

TREATMENT_BENEFIT = {
    "Classic Facials": "your skin is freshly cleansed and nourished from today's facial",
    "Machine & Luxe Facials": "today's machine treatment has just boosted absorption and hydration",
    "Laser & Energy Devices": "after laser or energy treatment your skin is more sensitive and needs gentle repair",
    "Slimming & Body Contouring": "your body treatment works best when skin stays firm and hydrated between sessions",
    "Body Care & Massage": "you're relaxed after today's massage and your skin is ready to absorb nourishment",
    "TCM & Wellness": "today's wellness session supports your balance from the inside",
    "Eye & Lash": "today's eye treatment has refreshed the delicate eye area",
    "Packages & Promos": "you've just completed part of your treatment program",
    "Other Service": "you've just finished today's treatment",
}

PRODUCT_ROLE = {
    "Cleansers & Toners": "a gentle daily cleanse keeps pores clear so today's results last",
    "Serums & Ampoules": "a concentrated serum continues the repair and glow at home every night",
    "Masks": "a weekly at-home mask recreates the salon effect between visits",
    "Moisturizers & Creams": "locking in moisture daily keeps the skin plump and protected",
    "Sun Protection": "daily SPF protects the fresh result from pigmentation and sensitivity",
    "Eye Care": "a targeted eye product keeps fine lines and puffiness down day to day",
    "Kits & Sets": "the set gives a complete routine at a better price than single items",
    "Tools & Accessories": "a few minutes with the tool at home keeps circulation and contour up",
    "Body Care": "regular body care keeps the skin smooth and supports your body treatment",
    "Other Retail": "it helps you keep today's results at home",
}

PERSONA_ANGLE = {
    "Skincare Retail Buyers": "Since you already love your home routine, the full-size {product} is the natural next step.",
    "Prepaid Package Redeemers": "As a package member, a trial or travel size of {product} is an easy add-on to try first.",
    "Slimming & Body Package Regulars": "To get the most out of your package sessions, add {product} to your routine between visits.",
    "Promo-Driven": "We can check today's member offer on {product} for you.",
    "Package Regulars": "As a package member, a trial or travel size of {product} is an easy add-on to try first.",
    "Package without trial size": "As a package member, you can use {product} at home between your sessions.",
    "default": "Some of our clients take {product} home after this kind of treatment.",
}


def persona_angle(persona: str | None, product: str, trial: str | None = None) -> str:
    """One sentence for the persona. trial is the name of a smaller size of the product, if there is one."""
    if persona and persona in PERSONA_ANGLE:
        tpl = PERSONA_ANGLE[persona]
    elif persona and persona.startswith("Promo-Driven"):
        tpl = PERSONA_ANGLE["Promo-Driven"]
    elif persona and "Package Regulars" in persona:
        tpl = PERSONA_ANGLE["Package Regulars"]
    else:
        tpl = PERSONA_ANGLE["default"]
    if "trial or travel size" in tpl:
        if trial is None:
            tpl = PERSONA_ANGLE["Package without trial size"]
        else:
            product = trial
    return tpl.format(product=product)


def talking_point(service_category: str, product_name: str, product_category: str,
                  persona: str | None = None, trial: str | None = None) -> str:
    benefit = TREATMENT_BENEFIT.get(service_category, TREATMENT_BENEFIT["Other Service"])
    role = PRODUCT_ROLE.get(product_category, PRODUCT_ROLE["Other Retail"])
    return f"“Because {benefit}, {role}. {persona_angle(persona, product_name, trial)}”"
