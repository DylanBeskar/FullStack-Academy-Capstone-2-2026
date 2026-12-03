

def select_category(text):

    if "low" in text.lower():
        return "low"
    elif "medium" in text.lower():
        return "medium"
    elif "high" in text.lower():
        return "high"
    else:
        return "critical"

def select_escalation(text):
    if "non-resolved" in text.lower():
        return "non-resolved"
    elif "resolved" in text.lower():
        return "resolved"
    else:
        return "high-risk"